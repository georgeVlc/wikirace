"""Evaluator-controlled browser environment."""
from .protocol import Observation


class Environment:
    def __init__(self, graph, source, target, max_clicks=30):
        """Initialize a browser at the source with a fixed click budget."""
        if source == target or source not in graph or target not in graph:
            raise ValueError('Need distinct valid endpoints')
        self._graph = graph
        self.target = target
        self.stack = [source]
        self.visited = {source}
        self.clicks = 0
        self.max_clicks = max_clicks
        self.route = [source]

    @property
    def success(self):
        """Return whether the active article is the target."""
        return self.stack[-1] == self.target

    def observe(self):
        """Reveal only the current page links, goal, budget and browser stack."""
        u = self.stack[-1]
        return Observation(u, self.target, self._graph[u], tuple(self.stack), self.clicks, self.max_clicks)

    def step(self, action):
        """Execute one valid hyperlink or Back action and charge one click."""
        if self.success or self.clicks >= self.max_clicks:
            raise ValueError('Game is over')
        u = self.stack[-1]
        if action.kind == 'click' and action.destination in self._graph[u]:
            self.stack.append(action.destination)
        elif action.kind == 'back' and len(self.stack) > 1:
            self.stack.pop()
        else:
            raise ValueError(f'Illegal action {action.kind}: {action.destination}')
        self.clicks += 1
        self.visited.add(self.stack[-1])
        self.route.append(self.stack[-1])
        return self.observe()
