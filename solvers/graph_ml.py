"""Frozen G5A MLP with accepted G6 projected inference; observed graph only."""
from collections import Counter, deque
from dataclasses import dataclass
from heapq import nsmallest
from hashlib import sha256
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from wikirace.protocol import Action, display
from wikirace.routing import KnownRoutes

MODEL_SHA = '1c982a0a11efcd55544ed5ad116ceb5e93cb99e5364e3cf1e65ed63a9334fc7a'

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(777,64)
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(64,95),nn.ReLU(),nn.Linear(95,64),nn.ReLU()) for _ in range(2)])
        self.head=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))

    def forward(self,x):
        h=F.relu(self.project(x))
        for layer in self.layers: h=layer(h)
        return 5*F.softplus(self.head(h).squeeze(-1))


def load_model(path):
    if sha256(path.read_bytes()).hexdigest()!=MODEL_SHA:
        raise ValueError('Not the exact frozen G5A checkpoint; obtain the original model_g5a.npz')
    model=MLP()
    with np.load(path,allow_pickle=False) as archive:
        state=model.state_dict()
        for name,value in state.items():
            a=archive[name]
            if a.shape!=tuple(value.shape) or a.dtype!=np.float32 or not np.isfinite(a).all():
                raise ValueError(f'Invalid tensor {name}')
            state[name]=torch.from_numpy(a.copy())
        model.load_state_dict(state,strict=True)
    return model.eval()

@dataclass
class Snapshot:
    nodes: tuple
    features: np.ndarray
    costs: np.ndarray

@dataclass
class Request:
    x: np.ndarray
    snap: Snapshot
    routes: KnownRoutes

def inputs(vectors, goal, features):
    cosine = np.einsum('ij,j->i',vectors,goal).reshape(-1,1)
    return np.concatenate((vectors, np.broadcast_to(goal,vectors.shape), cosine,features),axis=1).astype(np.float32,copy=False)

class Kernel:
    def __init__(self,model):
        self.model=model
        self.static=model.project.weight[:, :769].detach().contiguous()
        self.dynamic=model.project.weight[:, 769:].detach().contiguous()
        self.width=64

    @torch.inference_mode()
    def encode(self, vectors, goal):
        x = inputs(vectors, goal, np.zeros((len(vectors),8), np.float32))[:, :769].copy()
        return F.linear(torch.from_numpy(x), self.static, self.model.project.bias).numpy()

    @torch.inference_mode()
    def predict(self, cached, features):
        h = F.relu(torch.from_numpy(cached) + F.linear(torch.from_numpy(features), self.dynamic))
        for layer in self.model.layers:
            h = layer(h)
        result = 5 * F.softplus(self.model.head(h).squeeze(-1))
        a = result.numpy()
        if a.shape != (len(features),) or not np.isfinite(a).all():
            raise ValueError('Invalid G6 prediction')
        return a


class GraphML:
    def __init__(self,kernel,lookup):
        self.kernel=kernel
        self.model=kernel.model
        self.lookup=lookup
        self.beta,self.gamma=1.,25.
        self.adjacency={}
        self.vectors={}
        self.goal=None
        self.plan=deque()
        self.selected=None
        self.semantic_cache={}
        self.stats=dict(selections=0, graph_nodes_scored=0, graph_edges_processed=0, candidates_scored=0,
                        prediction_min_sum=0.,prediction_max_sum=0.,prediction_range_sum=0.,prediction_std_sum=0.,
                        selected_prediction_sum=0.,selected_travel_sum=0,selected_travel_histogram={},remote_selections=0,
                        different_from_beta1=0,back_actions=0,target_shortcuts=0,selected_semantic_sum=0.,
                        selected_learned_component_sum=0.,selected_semantic_component_sum=0.,different_from_learned_only=0,
                        static_cache_misses=0,static_cache_hits=0,observed_edges_added=0,graph_edges_prepared=0)
        self.incoming=Counter()
        self.index={}
        self.cached=np.empty((0,kernel.width),np.float32)
        self.degree=np.empty(0,np.float32)

    def record_selection(self, predicted, costs, i):
        """Diagnostics over feasible frontier candidates, once per selection."""
        low,high=float(predicted.min()),float(predicted.max())
        cost=int(costs[i]); w=self.stats
        w['prediction_min_sum']+=low; w['prediction_max_sum']+=high
        w['prediction_range_sum']+=high-low
        w['prediction_std_sum']+=float(predicted.std())
        w['selected_prediction_sum']+=float(predicted[i])
        w['selected_travel_sum']+=cost
        hist=w['selected_travel_histogram']; k=str(cost)
        hist[k]=hist.get(k,0)+1
        w['remote_selections']+=int(cost>1)
        # Counterfactual on THIS observation, not a second game trajectory.
        w['different_from_beta1']+=int(i!=int(np.argmin(predicted+costs)))

    def agent_stats(self):
        return self.stats.copy()

    def vector(self,v):
        if v not in self.vectors:
            self.vectors[v]=self.lookup(v)
        return self.vectors[v]

    def semantic(self,v):
        if v not in self.semantic_cache:
            h=(1-max(-1.,min(1.,float(self.vector(v)@self.goal))))/2
            self.semantic_cache[v]=(h,round(100*self.gamma*h)/100)
        return self.semantic_cache[v]

    def finish(self,req,predicted):
        snap=req.snap; costs=snap.costs
        # Same scalar cosine convention and hundredth quantization as Classical.
        # Only the pure classical delegate uses its static/FIFO tie order.
        sem=np.asarray([self.semantic(v) for v in snap.nodes],dtype=np.float32)
        semantic,prior=sem[:,0],sem[:,1]
        learned=predicted
        scores=learned+prior+costs
        if not np.isfinite(scores).all(): raise ValueError('Nonfinite frontier score')
        i=int(np.argmin(scores)); v=snap.nodes[i]
        self.plan.extend(req.routes.route(v))
        others=nsmallest(3,(j for j in range(len(scores)) if j!=i),key=lambda j:(scores[j],j))
        alternatives=tuple((snap.nodes[j],round(100*float(scores[j]))) for j in others)
        self.selected=(v,float(predicted[i]),int(costs[i]),float(scores[i]),len(scores),alternatives)
        w=self.stats; w['selections']+=1; w['graph_nodes_scored']+=len(snap.nodes); w['candidates_scored']+=len(scores)
        self.record_selection(predicted,costs,i)
        w['selected_semantic_sum']+=float(semantic[i]); w['selected_learned_component_sum']+=float(learned[i]); w['selected_semantic_component_sum']+=float(prior[i]); w['different_from_learned_only']+=int(i!=int(np.argmin(learned+costs)))
        self.components=(float(learned[i]),float(prior[i]))
        return self.next_action()

    def next_action(self):
        v,d,c,score,n,alternatives=self.selected
        kind,dest=self.plan.popleft()
        if kind=='back': self.stats['back_actions']+=1
        a,b=self.components
        return Action(kind,dest,f'G6 G5A beta=1 gamma=25: {display(v)}; prediction={d:.3f}; learned={a:.3f}; semantic={b:.3f}; travel={c}; score={score:.3f}; route left={len(self.plan)}',round(score*100),n,alternatives)

    def cache_rows(self, names):
        missing = [v for v in names if v not in self.index]
        if missing:
            n = len(self.index); end = n+len(missing)
            if end > len(self.cached):
                capacity = max(64, end, len(self.cached)*2)
                enlarged = np.empty((capacity,self.kernel.width),np.float32)
                enlarged[:n] = self.cached[:n]
                self.cached = enlarged
                deg = np.empty(capacity,np.float32); deg[:n] = self.degree[:n]; self.degree = deg
            self.cached[n:end] = self.kernel.encode(np.stack([self.vector(v) for v in missing]),self.goal)
            for j,v in enumerate(missing,n):
                self.index[v] = j
                self.degree[j] = np.log1p(self.incoming[v])/8
        self.stats['static_cache_misses'] += len(missing)
        self.stats['static_cache_hits'] += len(names)-len(missing)
        return np.fromiter((self.index[v] for v in names),dtype=np.int64,count=len(names))

    def prepare(self, obs):
        if obs.current not in self.adjacency:
            self.adjacency[obs.current] = obs.links
            self.incoming.update(obs.links)
            self.stats['observed_edges_added'] += len(obs.links)
            for v in obs.links:
                if v in self.index:
                    self.degree[self.index[v]] = np.log1p(self.incoming[v])/8
        if obs.target in obs.links:
            self.stats['target_shortcuts'] += 1
            return Action('click',obs.target,'Target is a visible hyperlink.')
        if self.plan:
            return self.next_action()
        routes = KnownRoutes(self.adjacency,obs.history,obs.max_clicks-obs.clicks)
        names = tuple(sorted(v for v in routes.distance if v not in self.adjacency))
        if not names:
            return Action('stop',reason='No unexplored frontier reachable within remaining budget.')
        if self.goal is None:
            self.goal = self.vector(obs.target)
        ix = self.cache_rows(names)
        costs = np.asarray([routes.distance[v] for v in names],np.float32)
        # Unexpanded candidates cannot be current or in the browser stack:
        # every observed current page, including intermediate route pages, is expanded.
        features = np.zeros((len(names),8),np.float32)
        features[:,4] = self.degree[ix]
        features[:,5] = np.minimum(costs.astype(np.float64),31)/30
        features[:,6] = 1
        features[:,7] = (obs.max_clicks-obs.clicks)/obs.max_clicks
        snap = Snapshot(names,features,costs)
        return Request(self.cached[ix],snap,routes)

    def decide(self,obs):
        req = self.prepare(obs)
        if isinstance(req,Request):
            return self.finish(req,self.kernel.predict(req.x,req.snap.features))
        return req

