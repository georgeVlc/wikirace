import json
from pathlib import Path
import unittest
import numpy as np
import torch
from solvers.graph_ml import MLP, Kernel, GraphML, inputs
from wikirace.protocol import Observation
from wikirace.runner import play
from wikirace.__main__ import selection, key, check_reference, provenance

ROOT=Path(__file__).resolve().parents[1]
class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def test_projected_math(self):
        torch.manual_seed(42); m=MLP().eval(); k=Kernel(m)
        self.assertEqual(sum(p.numel() for p in m.parameters()),78655)
        rng=np.random.default_rng(42); v=rng.normal(size=(80,384)).astype('float32'); t=rng.normal(size=384).astype('float32'); f=rng.normal(size=(80,8)).astype('float32')
        with torch.inference_mode(): expected=m(torch.from_numpy(inputs(v,t,f))).numpy()
        np.testing.assert_allclose(k.predict(k.encode(v,t),f),expected,rtol=1e-5,atol=1e-5)
    def test_graph_cache_and_legal_moves(self):
        torch.manual_seed(42); k=Kernel(MLP().eval()); rng=np.random.default_rng(1)
        v={x:rng.normal(size=384).astype('float32') for x in 'ABCDT'}; calls=[]
        def lookup(x): calls.append(x);return v[x]
        a=GraphML(k,lookup); r=a.decide(Observation('A','T',('B','C'),('A',),0,30))
        self.assertIn(r.destination,('B','C')); self.assertEqual(set(calls),{'B','C','T'})
        self.assertEqual(a.stats['static_cache_misses'],2);self.assertEqual(a.stats['graph_edges_prepared'],0)
        a2=GraphML(k,lookup);self.assertFalse(a2.index)
        g={'A':('B','C'),'B':('D',),'C':('T',),'D':(),'T':()}; r=play(g,'A','T',lambda:GraphML(k,lookup));self.assertTrue(r['success']);self.assertEqual(r['agent_work']['graph_edges_processed'],0)
    def test_published_task_selection_and_hashes(self):
        check_reference()
        for s in ('warm','cold'):
            r=json.loads((ROOT/'results/reference'/f'classical_{s}.json').read_text()); l=json.loads((ROOT/'results/reference'/f'llm_{s}.json').read_text());ix,sample=selection('llm',s,r['games'])
            self.assertEqual(ix,l['selected_full_indices']);self.assertEqual(sample,l['memory_sample_indices']); self.assertEqual([key(r['games'][i]) for i in ix],[key(t) for t in l['games']])
    def test_benchmark_resume(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from contextlib import redirect_stdout
        from io import StringIO
        import wikirace.__main__ as cli
        from solvers.classical import Classical
        g={'A':('B',),'B':('T',),'T':()}
        task=dict(source='A',target='T',optimal=2,band='1-2')
        factory=lambda:Classical(lambda _:np.ones(2,np.float32))
        with TemporaryDirectory() as d:
            r=Path(d); (r/'reference').mkdir(); ref=r/'reference/classical_warm.json'
            original=play(g,'A','T',factory); original.update(optimal=2,optimal_success=True,gap=0,stretch=1.)
            ref.write_text(json.dumps({'games':[original]})); before=ref.read_bytes()
            with patch.object(cli,'RESULTS',r), redirect_stdout(StringIO()):
                cli.benchmark('classical','warm',g,[task],{'fingerprint':'toy'},factory,{})
                path=r/'runs/classical_warm.json'; saved=path.read_bytes()
                cli.benchmark('classical','warm',g,[task],{'fingerprint':'toy'},factory,{})
                self.assertEqual(path.read_bytes(),saved)
                self.assertEqual(ref.read_bytes(),before)
                self.assertTrue(json.loads(saved)['complete'])
                with self.assertRaises(ValueError):
                    cli.benchmark('classical','warm',g,[task],{'fingerprint':'toy'},factory,{'changed':True})

    def test_exact_checkpoint_required(self):
        from tempfile import TemporaryDirectory
        from solvers.graph_ml import load_model
        with TemporaryDirectory() as d:
            p=Path(d)/'fake.npz';p.write_bytes(b'wrong')
            with self.assertRaises(ValueError):load_model(p)

if __name__=='__main__':unittest.main()
