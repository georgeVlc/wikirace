"""Shared game runner and metrics. Solvers never receive an Environment object."""
from dataclasses import asdict
from time import perf_counter, sleep
import tracemalloc
from statistics import mean
from .environment import Environment
from .protocol import display


def play(graph, source, target, factory, max_clicks=30, timeout=120, trace=None, delay=0):
    """Run one fresh solver under the browser rules, recording actions and elapsed time."""
    start = perf_counter()
    env = Environment(graph, source, target, max_clicks)
    solver = factory()
    failure = None
    if trace:
        trace({'event': 'start', 'current': source, 'target': target, 'clicks': 0, 'links': len(env.observe().links)})
    while not env.success and env.clicks < max_clicks:
        if perf_counter()-start >= timeout:
            failure = 'timeout'
            break
        action = solver.decide(env.observe())
        if perf_counter()-start >= timeout:
            failure = 'timeout'
            break
        if action.kind == 'stop':
            failure = 'stopped'
            if trace:
                trace({'event': 'stop', 'clicks': env.clicks, 'reason': action.reason})
            break
        before = env.stack[-1]
        try:
            obs = env.step(action)
        except ValueError as e:
            failure = 'illegal_action'
            if trace:
                trace({'event': 'error', 'reason': str(e)})
            break
        if trace:
            trace({'event': 'move', 'from': before, 'to': obs.current, 'clicks': env.clicks,
                   'available_links': len(obs.links), 'nodes_explored': len(env.visited), **asdict(action)})
        if delay:
            sleep(delay)
    if not env.success and failure is None:
        failure = 'click_budget'
    elapsed = perf_counter()-start
    result = {'source': source, 'target': target, 'success': env.success, 'clicks': env.clicks,
              'nodes_explored': len(env.visited), 'seconds': elapsed, 'failure': failure, 'route': env.route}
    stats = getattr(solver, 'selection_stats', None)
    if callable(stats):
        result['frontier_work'] = stats()
    agent_stats = getattr(solver, 'agent_stats', None)
    if callable(agent_stats):
        result['agent_work'] = agent_stats()
        if failure == 'stopped' and result['agent_work'].get('stop_reason'):
            result['failure'] = result['agent_work']['stop_reason']
    if trace:
        trace({'event': 'end', **result})
    return result


def evaluate(graph, task, factory, max_clicks=30, timeout=120, memory=True):
    """Score a task against its oracle and measure allocations in a separate deterministic replay."""
    s, t, d = task['source'], task['target'], task['optimal']
    r = play(graph, s, t, factory, max_clicks, timeout)
    r.update(optimal=d, band=task['band'], optimal_success=r['success'] and r['clicks']==d,
             gap=r['clicks']-d if r['success'] else None,
             stretch=r['clicks']/d if r['success'] else None, peak_python_bytes=None)
    if memory:
        # Separate timing and memory passes; tracing allocations affects speed.
        tracemalloc.start()
        try:
            replay = play(graph, s, t, factory, max_clicks, float('inf'))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if replay['route'] == r['route'] and replay['failure'] == r['failure']:
            r['peak_python_bytes'] = peak
    return r


def summarize(rows):
    """Aggregate game metrics, using successful games only for path quality."""
    n = len(rows)
    ok = [r for r in rows if r['success']]
    def avg(seq, key):
        """Average available values; return None when no observations exist."""
        vals = [r[key] for r in seq if r[key] is not None]
        return mean(vals) if vals else None
    summary = {'games': n, 'success_rate': len(ok)/n if n else None,
            'optimality_rate': sum(r['optimal_success'] for r in rows)/n if n else None,
            'average_path_length': avg(ok, 'clicks'), 'optimality_gap': avg(ok, 'gap'),
            'path_stretch': avg(ok, 'stretch'), 'mean_nodes_explored': avg(rows, 'nodes_explored'),
            'mean_seconds': avg(rows, 'seconds'), 'mean_peak_python_bytes': avg(rows, 'peak_python_bytes'),
            'memory_samples': sum(r['peak_python_bytes'] is not None for r in rows)}

    # Optional player telemetry; other solvers need not implement it.
    work = [r['frontier_work'] for r in rows if 'frontier_work' in r]
    if work:
        keys = ('selections', 'frontier_entries', 'examined', 'feasible_scored',
                'pruned_by_bound')
        totals = {k: sum(w[k] for w in work) for k in keys}
        entries, selections = totals['frontier_entries'], totals['selections']
        summary['frontier_work'] = {
            'games_with_stats': len(work), **totals,
            'pruning_rate': totals['pruned_by_bound'] / entries if entries else None,
            'mean_examined_per_selection': totals['examined'] / selections if selections else None,
        }
    return summary


def print_event(event):
    """Display the trace with actions, explanations and optional frontier telemetry."""
    kind = event['event']
    if kind == 'start':
        print(f"START {display(event['current'])} | target: {display(event['target'])} | {event['links']} links", flush=True)
    elif kind == 'move':
        print(f"[{event['clicks']:02d}] {event['kind'].upper():5} {display(event['from'])} -> {display(event['to'])}", flush=True)
        print(f"     {event['reason']} | frontier={event['frontier_size']} | explored={event['nodes_explored']} | links={event['available_links']}", flush=True)
        if event['alternatives']:
            print('     Other frontier candidates: '+', '.join(f'{display(v)} ({p/100:.2f})' for v,p in event['alternatives']), flush=True)
    elif kind == 'end':
        print(f"END {'SUCCESS' if event['success'] else event['failure']} | clicks={event['clicks']} | explored={event['nodes_explored']} | {event['seconds']:.3f}s", flush=True)
        print('Route: '+' -> '.join(map(display, event['route'])), flush=True)
        if 'frontier_work' in event:
            w = event['frontier_work']
            print(f"Frontier work: selections={w['selections']} | examined={w['examined']} | pruned={w['pruned_by_bound']} | entries={w['frontier_entries']}", flush=True)
    else:
        print(kind.upper(), event.get('reason',''), flush=True)
