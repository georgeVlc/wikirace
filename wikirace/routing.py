"""Shortest legal routes in a revealed graph with browser-back navigation."""
from collections import deque


class KnownRoutes:
    """One bounded, layered BFS for every reachable destination.

    A shortest route can be written as an initial sequence of browser-back
    actions followed by hyperlink clicks: any click later undone by Back can
    be removed without changing the final page. Inject history pages into BFS
    at their exact back cost, rather than treating them as zero-cost sources.
    Only observed adjacency lists may be expanded.
    """

    def __init__(self, adjacency, history, budget):
        """Build shortest known distances using layered history seeds and observed links."""
        self.distance = {}
        self.parent = {}
        queue = deque()
        for depth in range(budget + 1):
            if depth < len(history):
                u = history[-1 - depth]
                if u not in self.distance:
                    self.distance[u] = depth
                    self.parent[u] = None  # route begins with depth Back actions
                    queue.append(u)
            if depth == budget:
                break
            if not queue and depth >= len(history) - 1:
                break
            # All queued vertices have distance == depth. Future history seeds
            # must not be inserted until their own distance layer is reached.
            for _ in range(len(queue)):
                u = queue.popleft()
                for v in adjacency.get(u, ()):
                    if v not in self.distance:
                        self.distance[v] = depth + 1
                        self.parent[v] = u
                        queue.append(v)

    def route(self, destination):
        """Reconstruct only the selected route; None if not within budget."""
        if destination not in self.distance:
            return None
        suffix = []
        u = destination
        while self.parent[u] is not None:
            suffix.append(('click', u))
            u = self.parent[u]
        return [('back', None)] * self.distance[u] + list(reversed(suffix))
