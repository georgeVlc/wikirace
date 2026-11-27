"""Run the three final WikiRace solvers on the fixed held-out benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
from . import data, splits, embeddings
from .oracle import reverse, distances
from .runner import play, evaluate, summarize, print_event

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'assets'
RESULTS=ROOT/'results'
BANDS=('1-2','3-4','5-6','7+')
SPLITS=('warm','cold')
METHODS=('classical','graph_ml','llm')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    return json.loads((ASSETS/'manifest.json').read_text())


def require_asset(name):
    p=ASSETS/name
    if not p.is_file():
        raise FileNotFoundError(f'Missing {p}. Run import-assets from the original repository; see README.')
    if digest(p)!=provenance()['assets'][name]:
        raise ValueError(f'Asset hash mismatch: {p}')
    return p


def import_assets(old):
    """Copy only the original final assets, after verifying the published hashes."""
    old=Path(old).expanduser().resolve()
    sources={'splits.json':old/'data/splits.json','model_g5a.npz':old/'approaches/graph_ml/input/model_g5a.npz',
             **{f'test_{s}.npz':old/f'approaches/classical/input/test_{s}.npz' for s in SPLITS}}
    for name,p in sources.items():
        if not p.is_file() or digest(p)!=provenance()['assets'][name]:
            raise ValueError(f'Missing or incorrect original asset: {p}')
        target=ASSETS/name
        if target.exists() and digest(target)!=digest(p): raise ValueError(f'Refusing to overwrite {target}')
    raw=old/'data/raw'
    if all((raw/n).is_file() for n in ('articles.tsv','links.tsv')):
        graph=data.load(raw)
        if data.fingerprint(graph)!=provenance()['graph_sha256']: raise ValueError('Original dataset hash mismatch')
        dest=ASSETS/'raw'; dest.mkdir(exist_ok=True)
        for n in ('articles.tsv','links.tsv'):
            if (dest/n).exists() and digest(dest/n)!=digest(raw/n): raise ValueError(f'Refusing to overwrite {dest/n}')
            shutil.copyfile(raw/n,dest/n)
    for name,p in sources.items():
        if not (ASSETS/name).exists(): shutil.copyfile(p,ASSETS/name)
    print('Exact final assets imported. No original files changed.')


def check_reference():
    pinned=provenance()
    for name,h in pinned['reference_sha256'].items():
        if digest(RESULTS/'reference'/name)!=h: raise ValueError(f'Changed reference evidence: {name}')
    for name,h in pinned['release_source_sha256'].items():
        if digest(ROOT/name)!=h: raise ValueError(f'Changed final release source: {name}')


def context(split):
    check_reference()
    manifest=splits.read(require_asset('splits.json'))
    graph=data.load(ASSETS/'raw')
    if data.fingerprint(graph)!=provenance()['graph_sha256']: raise ValueError('Dataset fingerprint mismatch')
    g=splits.graph_for(graph,manifest,'test_'+split)
    tasks=manifest['tasks']['test_'+split]
    ref=json.loads((RESULTS/'reference'/f'classical_{split}.json').read_text())['games']
    if len(tasks)!=1000 or [key(t) for t in tasks]!=[key(t) for t in ref]: raise ValueError('Manifest/reference task mismatch')
    return g,tasks,manifest


def key(t): return tuple(t[k] for k in ('source','target','optimal','band'))


def solver(method,split,g):
    if method=='llm':
        from solvers.llm import Ollama,Agent
        backend=Ollama(); cfg=backend.preflight()
        # Reference policy is pinned by preflight and the unchanged source; allow different hardware versions, log actual config.
        return lambda:Agent(backend,120),cfg
    cache=embeddings.TitleEmbeddings(require_asset('test_'+split+'.npz'),g.keys())
    if method=='classical':
        from solvers.classical import Classical
        return lambda:Classical(cache.lookup),dict(embeddings=cache.info,weight=50,alpha=0,mu=1.,selection='exact',routing='graph')
    import torch
    import numpy as np
    from solvers.graph_ml import load_model,Kernel,GraphML,MODEL_SHA
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(False)
    kernel=Kernel(load_model(require_asset('model_g5a.npz')))
    return lambda:GraphML(kernel,cache.lookup),dict(embeddings=cache.info,model_sha256=MODEL_SHA,implementation='projected',architecture='nodewise_mlp_95',torch_version=torch.__version__,numpy_version=np.__version__,threads=1,inference_device='cpu',heuristic_weight=1.,semantic_weight=25.)


def selection(method,split,tasks):
    if method!='llm': ix=list(range(len(tasks)))
    else:
        plan=json.loads((RESULTS/'reference/subset_plan.json').read_text())
        ix=plan['splits']['test_'+split]['indices']
        counts=dict.fromkeys(BANDS,0); expected=[]
        for i,t in enumerate(tasks):
            b=t['band']
            if counts[b]<plan['quotas'][b]: expected.append(i); counts[b]+=1
        if ix!=expected: raise ValueError('Subset plan mismatch')
    rng=random.Random(42); sample=set()
    for b in BANDS:
        pool=[i for i,t in enumerate(tasks) if t['band']==b]
        sample.update(rng.sample(pool,min(10,len(pool))))
    if method=='classical': sample=set(ix)
    return ix,[j for j,i in enumerate(ix) if i in sample]


def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n'); tmp.replace(path)


def benchmark(method,split,g,tasks,manifest,factory,cfg):
    ix,sample=selection(method,split,tasks); selected=[tasks[i] for i in ix]
    cfg.update(max_clicks=30,timeout=120)
    # Record source hashes for this compact release; these differ from the original repository layout.
    cfg['release_source_sha256']={str(p.relative_to(ROOT)):digest(p) for d in ('solvers','wikirace') for p in sorted((ROOT/d).glob('*.py'))}
    meta=dict(method=method,split='test_'+split,seed=42,graph_sha256=manifest['fingerprint'],config=cfg,
              task_sha256=hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest(),
              expected_games=len(ix),selected_full_indices=ix,memory_sample_indices=sample)
    path=RESULTS/'runs'/f'{method}_{split}.json'; rows=[]
    if path.exists():
        old=json.loads(path.read_text()); rows=old['games']
        if any(old.get(k)!=v for k,v in meta.items()) or len(rows)>len(ix) or [key(r) for r in rows]!=[key(t) for t in selected[:len(rows)]]:
            raise ValueError('Existing run differs; move it aside before starting a new run')
        print(f'Resuming {len(rows)}/{len(ix)}',flush=True)
    rev=reverse(g); cache={}
    for i,t in enumerate(selected):
        if t['target'] not in cache: cache[t['target']]=distances(rev,t['target'])
        if cache[t['target']].get(t['source'])!=t['optimal']: raise ValueError('Oracle mismatch')
        if i<len(rows): continue
        r=evaluate(g,t,factory,memory=i in sample); rows.append(r)
        if method=='llm' or len(rows)%10==0 or len(rows)==len(ix):
            atomic(path,dict(meta,complete=len(rows)==len(ix),games=rows,overall=summarize(rows),by_difficulty={b:summarize([x for x in rows if x['band']==b]) for b in BANDS}))
        print(f'{i+1}/{len(ix)} | {r["clicks"]} clicks | {r["seconds"]:.3f}s | {"success" if r["success"] else r["failure"]}',flush=True)
    print(json.dumps(summarize(rows),indent=2)); print('Saved:',path)
    original=json.loads((RESULTS/'reference'/f'{method}_{split}.json').read_text())['games']
    fields=('route','success','failure','clicks','nodes_explored','optimal','optimal_success','gap','stretch')
    matches=sum(all(a[k]==b[k] for k in fields) for a,b in zip(rows,original))
    print(f'Original navigation record parity: {matches}/{len(original)}')
    if matches!=len(original): print('WARNING: reproduction differs from the original; preserve both reports and investigate.')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    imp=sub.add_parser('import-assets'); imp.add_argument('original_repo')
    sub.add_parser('download'); sub.add_parser('check')
    for cmd in ('demo','benchmark'):
        q=sub.add_parser(cmd); q.add_argument('--method',choices=METHODS,required=True); q.add_argument('--split',choices=SPLITS,default='warm')
        if cmd=='demo':
            q.add_argument('--index',type=int,default=0); q.add_argument('--count',type=int,default=1,help='Number of consecutive fixed tasks to demonstrate'); q.add_argument('--source'); q.add_argument('--target'); q.add_argument('--delay',type=float,default=0.)
        else: q.add_argument('--all-splits',action='store_true')
    args=p.parse_args()
    if args.command=='import-assets': import_assets(args.original_repo); return
    if args.command=='download': data.fetch(ASSETS/'raw'); return
    if args.command=='check':
        check_reference()
        for name in provenance()['assets']: print(name,require_asset(name))
        for split in SPLITS:
            g,tasks,_=context(split); rev=reverse(g); cache={}
            for t in tasks:
                if t['target'] not in cache: cache[t['target']]=distances(rev,t['target'])
                if cache[t['target']].get(t['source'])!=t['optimal']: raise ValueError(f'Oracle mismatch in {split}')
            print(f'{split}: 1,000 oracle distances verified')
        print('Asset and reference hashes, task identities and dataset fingerprint verified.'); return
    for split in (SPLITS if getattr(args,'all_splits',False) else (args.split,)):
        g,tasks,manifest=context(split); factory,cfg=solver(args.method,split,g)
        if args.command=='benchmark': benchmark(args.method,split,g,tasks,manifest,factory,cfg); continue
        if args.delay<0: p.error('--delay must be nonnegative')
        if bool(args.source)!=bool(args.target): p.error('--source and --target must be given together')
        if args.source:
            if args.count!=1: p.error('--count applies to manifest tasks only')
            s,t=args.source,args.target
            if s not in g or t not in g or s==t: p.error('Use two distinct raw article IDs present in the split')
        else:
            if not 0<=args.index<len(tasks) or not 1<=args.count<=len(tasks)-args.index: p.error('Index/count out of range')
        endpoints=[(s,t)] if args.source else [(row['source'],row['target']) for row in tasks[args.index:args.index+args.count]]
        for s,t in endpoints:
            play(g,s,t,factory,trace=print_event,delay=args.delay)
            print('Oracle directed distance (after game):',distances(reverse(g),t).get(s,'unreachable'))

if __name__=='__main__': main()
