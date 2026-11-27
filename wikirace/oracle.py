"""Evaluator only. Reverse BFS yields exact directed distance to one target."""
from collections import deque


def reverse(graph):
    """Construct incoming adjacency for the evaluator, never for a solver."""
    rev = {u: [] for u in graph}
    for u, vs in graph.items():
        for v in vs:
            rev[v].append(u)
    return rev


def distances(rev, target):
    """Run reverse BFS to obtain exact directed distances to the target."""
    d = {target: 0}
    q = deque([target])
    while q:
        u = q.popleft()
        for v in rev[u]:
            if v not in d:
                d[v] = d[u] + 1
                q.append(v)
    return d
