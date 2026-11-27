"""Privileged task generation; graph splits and task labels are evaluator-only."""
import json
from .data import induced, fingerprint


def band(d):
    """Assign the exact oracle distance to a fixed difficulty band."""
    return '1-2' if d <= 2 else '3-4' if d <= 4 else '5-6' if d <= 6 else '7+'


def audit(m):
    """Reject overlapping partitions, duplicated tasks and invalid task endpoints."""
    n, t = m['nodes'], m['targets']
    core, va, te = map(set, (n['core'], n['val_new'], n['test_new']))
    tr, vt, tt = map(set, (t['train'], t['val'], t['test']))
    if core & va or core & te or va & te:
        raise ValueError('Node split overlap')
    if tr & vt or tr & tt or vt & tt or tr | vt | tt != core:
        raise ValueError('Target split overlap or missing targets')
    seen = set()
    allowed = {'train': tr, 'val_warm': vt, 'test_warm': tt, 'val_cold': va, 'test_cold': te}
    for k, tasks in m['tasks'].items():
        for row in tasks:
            s, dest, d = row['source'], row['target'], row['optimal']
            if (s, dest) in seen or s not in core or dest not in allowed[k] or s == dest or d <= 0 or row['band'] != band(d):
                raise ValueError(f'Invalid/overlapping task: {k} {row}')
            seen.add((s, dest))


def graph_for(graph, m, split):
    """Validate the dataset fingerprint and construct the requested split graph."""
    if fingerprint(graph) != m['fingerprint']:
        raise ValueError('Graph changed since manifest generation')
    nodes = m['nodes']['core'][:]
    if split == 'val_cold':
        nodes += m['nodes']['val_new']
    elif split == 'test_cold':
        nodes += m['nodes']['test_new']
    return induced(graph, nodes)


def read(path):
    """Load and audit an existing split manifest."""
    m = json.loads(path.read_text(encoding='utf-8'))
    audit(m)
    return m
