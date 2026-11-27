"""Regenerate the final statistical tables and vector/300-DPI figures from saved reports.
Run from anywhere: python analysis/analyze.py [--runs]. No model or dataset required.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wikirace.runner import summarize
METHODS=('classical','graph_ml','llm'); SPLITS=('warm','cold'); BANDS=('1-2','3-4','5-6','7+')
LABELS=dict(classical='Classical',graph_ml='Graph ML',llm='LLM')
COLORS=dict(classical='#3B6792',graph_ml='#16877A',llm='#B46B32')
KEYS=('source','target','optimal','band')

def key(r): return tuple(r[k] for k in KEYS)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def same(a,b): return all(a[k]==b[k] for k in ('route','success','failure','clicks','nodes_explored','optimal','optimal_success','gap','stretch'))

def verify(rows,n):
    assert len(rows)==n and len({key(r) for r in rows})==n
    for r in rows:
        route=r['route']; d=r['optimal']; c=r['clicks']; ok=r['success']
        assert route[0]==r['source'] and route[-1]==r['target'] if ok else route[0]==r['source'] and r['target'] not in route
        assert c==len(route)-1 and c<=30 and len(set(route))==r['nodes_explored']
        assert d>0 and r['optimal_success']==(ok and c==d) and (r['failure'] is None)==ok
        assert r['gap']==(c-d if ok else None) and r['stretch']==(c/d if ok else None)
        assert not ok or c>=d
        assert r['seconds']>=0

def load_panels(runs=False):
    root=ROOT/'results'; ref=root/'reference'; manifest=load(ROOT/'assets/manifest.json')
    for name,h in manifest['reference_sha256'].items(): assert sha(ref/name)==h,(name,'hash mismatch')
    plan=load(ref/'subset_plan.json'); freeze=load(ref/'original_freeze.json'); reports={}; full={}; matched={}
    assert freeze['status']=='frozen' and freeze['implementation']=='projected'
    assert plan['freeze_sha256']==sha(ref/'original_freeze.json')
    assert plan['manifest_sha256']==manifest['assets']['splits.json']
    assert plan['graph_sha256']==manifest['graph_sha256']
    assert plan['quotas']==dict(zip(BANDS,[63,63,62,62]))
    for s in SPLITS:
        ix=plan['splits']['test_'+s]['indices']; counts=Counter()
        for m in METHODS:
            r=load((root/('runs' if runs else 'reference'))/f'{m}_{s}.json'); rows=r['games']; n=250 if m=='llm' else 1000
            verify(rows,n); assert r.get('complete',True)
            if runs:
                reference=load(ref/f'{m}_{s}.json')['games']; assert [key(x) for x in rows]==[key(x) for x in reference]
                assert r['config']['release_source_sha256']==manifest['release_source_sha256']
                print(f'{m}/{s}: route parity {sum(same(a,b) for a,b in zip(rows,reference))}/{n}')
            assert r['graph_sha256']==manifest['graph_sha256'] and r['split']=='test_'+s
            cfg=r['config']; assert cfg['max_clicks']==30 and cfg['timeout']==120
            if m=='classical':
                assert (cfg['weight'],cfg['alpha'],cfg['mu'],cfg['selection'],cfg['routing'])==(50,0,1.,'exact','graph')
            elif m=='graph_ml':
                assert cfg['model_sha256']==freeze['model_sha256'] and cfg['implementation']=='projected'
                assert cfg['heuristic_weight']==1 and cfg['semantic_weight']==25 and cfg['inference_device']=='cpu'
                if not runs: assert cfg['code_sha256']==freeze['code_sha256'] and cfg['manifest_sha256']==plan['manifest_sha256']
            else:
                assert cfg['digest']=='0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0'
                assert cfg['prompt_sha256']=='dd75f35a4ca9dd7b5df115f3957a3e1e61584ff4e9f5dabec2451cb1e77953e4'
                if not runs:
                    assert r['plan_sha256']==sha(ref/'subset_plan.json') and r['selected_full_indices']==r['completed_full_indices']==ix
                    assert r['task_sha256']==plan['splits']['test_'+s]['subset_task_sha256']
            if m!='llm': assert cfg['embeddings']['sha256']==manifest['assets']['test_'+s+'.npz']
            if not runs:
                for k,v in summarize(rows).items():
                    if k!='frontier_work': assert r['overall'][k]==v or (isinstance(v,(float,int)) and np.isclose(r['overall'][k],v,rtol=1e-12,atol=1e-12)),(m,s,k)
            reports[s,m]=r
            if m!='llm': full[s,m]=rows; matched[s,m]=[rows[i] for i in ix]
            else: matched[s,m]=rows
        assert [key(r) for r in full[s,'classical']]==[key(r) for r in full[s,'graph_ml']]
        expected=[]
        for i,r in enumerate(full[s,'classical']):
            b=r['band']
            if counts[b]<plan['quotas'][b]: expected.append(i); counts[b]+=1
        assert expected==ix
        for m in METHODS: assert [key(r) for r in matched[s,m]]==[key(r) for r in matched[s,'llm']]
    return full,matched,reports

def metrics(rows):
    m=summarize(rows); clicks=sum(r['clicks'] for r in rows); revisit=sum(len(r['route'])-len(set(r['route'])) for r in rows)
    m.update(successes=sum(r['success'] for r in rows),optimal_successes=sum(r['optimal_success'] for r in rows),clicks=clicks,revisits=revisit,revisit_rate=revisit/clicks if clicks else 0,
             gameplay_seconds=sum(r['seconds'] for r in rows),failures=dict(Counter(r['failure'] for r in rows if not r['success'])),distinct_targets=len({r['target'] for r in rows}),
             games_repeated_transition=sum(len(set(zip(r['route'],r['route'][1:])))<r['clicks'] for r in rows),
             failures_repeated_transition=sum(not r['success'] and len(set(zip(r['route'],r['route'][1:])))<r['clicks'] for r in rows))
    return {k:v for k,v in m.items() if k!='frontier_work'}

def bootstrap_parts(a,b, rng, draws=20000):
    groups=defaultdict(list)
    for x,y in zip(a,b):
        assert key(x)==key(y); groups[x['target']].append(int(x['success'])-int(y['success']))
    sums=np.array([sum(v) for _,v in sorted(groups.items())]); sizes=np.array([len(v) for _,v in sorted(groups.items())]); out=[]
    for start in range(0,draws,1000):
        idx=rng.integers(len(sizes),size=(min(1000,draws-start),len(sizes)))
        out.append(sums[idx].sum(1)/sizes[idx].sum(1))
    return np.concatenate(out)

def paired(panel,a,b):
    rng=np.random.default_rng(42); draws={}; result={}
    for s in SPLITS:
        x,y=panel[s,a],panel[s,b]; draws[s]=bootstrap_parts(x,y,rng); result[s]=pair_metrics(x,y,draws[s])
    result['combined']=pair_metrics(panel['warm',a]+panel['cold',a],panel['warm',b]+panel['cold',b],(draws['warm']+draws['cold'])/2)
    return result

def pair_metrics(a,b,draws):
    both=[(x,y) for x,y in zip(a,b) if x['success'] and y['success']]; gained=sum(x['success'] and not y['success'] for x,y in zip(a,b)); lost=sum(y['success'] and not x['success'] for x,y in zip(a,b));
    return dict(n=len(a),both_success=len(both),gained=gained,lost=lost,neither=len(a)-len(both)-gained-lost,delta=(gained-lost)/len(a),ci95=np.quantile(draws,[.025,.975]).tolist(),common_click_delta=float(np.mean([x['clicks']-y['clicks'] for x,y in both])) if both else None,common_stretch_delta=float(np.mean([x['stretch']-y['stretch'] for x,y in both])) if both else None)

def sumwork(rows,kind,keys):
    return {k:sum(r.get(kind,{}).get(k,0) for r in rows) for k in keys}

def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r));
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def aggregate(full,matched,reports):
    out={}; flat=[]; bands=[]; pairs=[]
    for scope,panel,methods in [('full',full,METHODS[:2]),('matched',matched,METHODS)]:
        out[scope]={};
        for m in methods:
            out[scope][m]={}
            for s in (*SPLITS,'combined'):
                rows=panel[s,m] if s!='combined' else panel['warm',m]+panel['cold',m]
                mm=metrics(rows); out[scope][m][s]=mm; flat.append(dict(scope=scope,method=m,split=s,**mm))
                for b in BANDS: bands.append(dict(scope=scope,method=m,split=s,band=b,**metrics([r for r in rows if r['band']==b])))
        for a,b in [('graph_ml','classical')]+([('graph_ml','llm'),('classical','llm')] if scope=='matched' else []):
            for s,v in paired(panel,a,b).items(): pairs.append(dict(scope=scope,a=a,b=b,split=s,**v))
    out['by_difficulty']=bands;out['paired']=pairs
    out['work']={}
    for m,panel in [('classical',full),('graph_ml',full),('llm',matched)]:
        rows=panel['warm',m]+panel['cold',m]
        keys={'classical':['selections','frontier_entries','examined','feasible_scored','pruned_by_bound'],'graph_ml':['selections','graph_nodes_scored','graph_edges_prepared','graph_edges_processed','static_cache_hits','static_cache_misses','observed_edges_added'],'llm':['requests','prompt_tokens','generated_tokens','prompt_eval_ns','eval_ns','server_total_ns','invalid_responses','cached_prompt_tokens','grounding_requests','navigation_requests','mask_interventions']}[m]
        out['work'][m]=sumwork(rows,'frontier_work' if m=='classical' else 'agent_work',keys)
    out['llm_reused']={s:len(reports[s,'llm'].get('reused_full_indices',[])) for s in SPLITS}
    out['outcome_overlap']={str(k):v for k,v in Counter(tuple(int(r['success']) for r in group) for s in SPLITS for group in zip(*(matched[s,m] for m in METHODS))).items()}
    return out,flat,bands,pairs

def figures(out,folder):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':300,'pdf.fonttype':42,'axes.labelsize':10,'legend.frameon':False})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(folder/f'{name}.pdf',bbox_inches='tight');fig.savefig(folder/f'{name}.png',bbox_inches='tight');plt.close(fig)
    def bar(scope,name):
        methods=METHODS if scope=='matched' else METHODS[:2]; fig,ax=plt.subplots(figsize=(6.8,3.8)); x=np.arange(3); width=.23 if len(methods)==3 else .32
        for i,m in enumerate(methods):
            vals=[100*out[scope][m][s]['success_rate'] for s in (*SPLITS,'combined')]; b=ax.bar(x+(i-(len(methods)-1)/2)*width,vals,width,label=LABELS[m],color=COLORS[m]);ax.bar_label(b,fmt='%.1f',padding=3,fontsize=9)
        ax.set(xticks=x,xticklabels=['Warm','Cold','Combined'],ylabel='Success (%)',ylim=(0,70));ax.legend(ncol=len(methods),loc='upper center');ax.grid(axis='y',alpha=.2);save(fig,name)
    bar('full','01_full_success');bar('matched','02_matched_success')
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(4); width=.24
    for i,m in enumerate(METHODS):
        vals=[100*next(r['success_rate'] for r in out['by_difficulty'] if r['scope']=='matched' and r['method']==m and r['split']=='combined' and r['band']==b) for b in BANDS];ax.bar(x+(i-1)*width,vals,width,label=LABELS[m],color=COLORS[m])
    ax.set(xticks=x,xticklabels=BANDS,xlabel='Oracle shortest path (clicks)',ylabel='Success (%)',ylim=(0,100));ax.legend(ncol=3);ax.grid(axis='y',alpha=.2);save(fig,'03_difficulty')
    fig,ax=plt.subplots(figsize=(7,3.7)); vals=[out['matched'][m]['combined']['mean_seconds']*1000 for m in METHODS]; bars=ax.barh([LABELS[m] for m in METHODS],vals,color=[COLORS[m] for m in METHODS]);ax.set_xscale('log');ax.set_xlim(1,100000);ax.set_xlabel('Mean gameplay latency (ms; log scale)');ax.invert_yaxis();ax.bar_label(bars,labels=[f'{v:,.2f}' for v in vals],padding=4);ax.grid(axis='x',alpha=.2);save(fig,'04_runtime')
    fig,ax=plt.subplots(figsize=(7,3.8)); vals=[100*out['matched'][m]['combined']['revisit_rate'] for m in METHODS];ax.bar([LABELS[m] for m in METHODS],vals,color=[COLORS[m] for m in METHODS]);ax.set(ylabel='Revisited arrivals (% of clicks)',ylim=(0,70));ax.grid(axis='y',alpha=.2);save(fig,'05_revisits')
    fig,ax=plt.subplots(figsize=(7,4.2)); rows=[r for r in out['paired'] if r['split']=='combined']; y=np.arange(len(rows)); ds=np.array([r['delta']*100 for r in rows]); ci=np.array([r['ci95'] for r in rows])*100; ax.errorbar(ds,y,xerr=[ds-ci[:,0],ci[:,1]-ds],fmt='o',color='#16877A',capsize=4);ax.axvline(0,color='gray',linestyle='--');ax.set(yticks=y,yticklabels=[f"{LABELS[r['a']]} vs {LABELS[r['b']]} ({r['scope']})" for r in rows],xlabel='Paired success difference (percentage points)');ax.invert_yaxis();ax.grid(axis='x',alpha=.2);save(fig,'06_paired_intervals')
    ab=load(ROOT/'analysis/ablation_history.json');fig,ax=plt.subplots(figsize=(8,4)); r=ab['graph_warm']; x=np.arange(len(r)); ax.bar(x,[v['success']*100 for v in r],color=['#16877A' if v['variant']=='G5A' else '#8193A2' for v in r]);ax.axhline(55.3,linestyle='--',color='#3B6792',label='Classical validation');ax.set(xticks=x,xticklabels=[v['variant'] for v in r],ylabel='Warm validation success (%)',ylim=(0,70));ax.tick_params(axis='x',rotation=40);ax.legend();save(fig,'07_ablations')

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',action='store_true');args=p.parse_args();full,matched,reports=load_panels(args.runs);out,flat,bands,pairs=aggregate(full,matched,reports)
    folder=ROOT/'analysis'/('reproduced' if args.runs else 'published');folder.mkdir(exist_ok=True)
    (folder/'statistics.json').write_text(json.dumps(out,indent=2)+'\n');csvwrite(folder/'metrics.csv',flat);csvwrite(folder/'difficulty.csv',bands);csvwrite(folder/'paired.csv',pairs);figures(out,folder);print('Wrote',folder)
if __name__=='__main__':main()
