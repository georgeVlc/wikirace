"""Frozen online semantic best-first solver. No privileged graph access.

Priority in integer hundredths: round(5000*h) + 100*legal_travel.
The first-discovery depth, lexical heuristic and experimental selection modes
are deliberately absent. Only revealed hyperlinks may be used for routing.
"""
from collections import deque
from heapq import nsmallest
from wikirace.protocol import Action, display
from wikirace.routing import KnownRoutes

WEIGHT = 50
MOVE_PENALTY = 100  # one unit of score, expressed in hundredths


class Buckets:
    """Integer priorities with FIFO ties; bit mask locates the minimum bucket."""

    def __init__(self):
        """Start with an empty frontier."""
        self.q = {}
        self.mask = 0
        self.size = 0

    def push(self, p, v):
        """Append a new article to its static-priority bucket."""
        self.q.setdefault(p, deque()).append(v)
        self.mask |= 1 << p
        self.size += 1

    def restore(self, entries):
        """Return inspected entries to the front, preserving original FIFO order."""
        for p, v in reversed(entries):
            self.q.setdefault(p, deque()).appendleft(v)
            self.mask |= 1 << p
            self.size += 1

    def min_priority(self):
        """Return the smallest nonempty bucket index without removing an entry."""
        return (self.mask & -self.mask).bit_length() - 1 if self.mask else None

    def pop(self):
        """Remove the oldest entry in the lowest-priority bucket."""
        p = self.min_priority()
        v = self.q[p].popleft()
        if not self.q[p]:
            del self.q[p]
            self.mask ^= 1 << p
        self.size -= 1
        return p, v


class Classical:
    """One game of the frozen solver; takes only a title-vector lookup callable."""

    def __init__(self, embedding_lookup):
        """Allocate private per-game state; shared embeddings are read-only."""
        self.embedding_lookup = embedding_lookup
        self.goal_embedding = None
        self.similarities = {}
        self.discovered = set()
        self.adjacency = {}  # keys are expanded (visited) articles only
        self.frontier = Buckets()
        self.plan = deque()
        self.selected = None
        self._selection_stats = dict(selections=0, frontier_entries=0, examined=0,
                                     feasible_scored=0, pruned_by_bound=0)

    def _score(self, v):
        """Cache the cosine distance once per discovery and quantize its weight."""
        sim = float(self.embedding_lookup(v) @ self.goal_embedding)
        sim = max(-1.0, min(1.0, sim))  # guard floating-point roundoff
        h = (1.0 - sim) / 2.0
        self.similarities[v] = (sim, h)
        return round(100 * WEIGHT * h)

    def _discover(self, obs):
        """Record this page's outgoing links, scoring only newly revealed IDs."""
        u = obs.current
        if u in self.adjacency:
            return
        self.adjacency[u] = obs.links
        for v in obs.links:
            if v not in self.discovered:
                self.discovered.add(v)
                self.frontier.push(self._score(v), v)

    def selection_stats(self):
        """Return a copy of counters, recorded once per actual selection."""
        return self._selection_stats.copy()

    def _select(self, obs):
        """Find the exact feasible minimum of static score + travel penalty.

        Compute known legal distances once, then scan static priorities until
        the next lower bound cannot beat the incumbent. Restore all unchosen
        unexpanded nodes, even if currently unreachable: future links may help.
        Earlier static/FIFO order wins equal dynamic scores.
        """
        routes = KnownRoutes(self.adjacency, obs.history, obs.max_clicks - obs.clicks)
        popped, scored = [], []
        best_score = None
        best = None
        examined = 0
        entries = self.frontier.size
        bound = None
        while self.frontier.size:
            if best_score is not None:
                lower = self.frontier.min_priority() + MOVE_PENALTY
                if lower >= best_score:
                    bound = lower
                    break
            p, v = self.frontier.pop()
            examined += 1
            if v in self.adjacency:
                continue
            popped.append((p, v))
            cost = routes.distance.get(v)
            if cost is None:
                continue
            score = p + MOVE_PENALTY * cost
            item = (p, v, cost, score)
            scored.append(item)
            if best_score is None or score < best_score:
                best_score, best = score, item
        skipped = self.frontier.size if bound is not None else 0
        stats = self._selection_stats
        stats['selections'] += 1
        stats['frontier_entries'] += entries
        stats['examined'] += examined
        stats['feasible_scored'] += len(scored)
        stats['pruned_by_bound'] += skipped
        if best is None:
            self.frontier.restore(popped)
            return
        p, v, cost, score = best
        self.frontier.restore([(base, node) for base, node in popped if node != v])
        self.plan.extend(routes.route(v))
        others = nsmallest(3, (x for x in scored if x[1] != v), key=lambda x: x[3])
        alternatives = tuple((x[1], x[3]) for x in others)
        self.selected = (v, p, cost, score, examined, skipped, bound, alternatives, len(scored))

    def decide(self, obs):
        """Return one legal move; keep the selected route until arrival.

        A visible target always overrides the plan. Only the selected article
        is removed from the frontier; the browser executes every route action.
        """
        if self.goal_embedding is None:
            self.goal_embedding = self.embedding_lookup(obs.target)
            self.discovered.add(obs.current)
        self._discover(obs)
        if obs.target in obs.links:
            return Action('click', obs.target, 'Target is a visible hyperlink.', frontier_size=self.frontier.size)
        if not self.plan:
            self._select(obs)
        if not self.plan:
            return Action('stop', reason='No unexplored frontier reachable within remaining budget.')
        v, base, cost, score, examined, skipped, bound, alternatives, feasible = self.selected
        kind, dest = self.plan.popleft()
        sim, h = self.similarities[v]
        reason = (f'Frontier choice: {display(v)}; priority={score/100:.2f}; '
                  f'cosine={sim:.4f}; h={h:.4f}; route steps left={len(self.plan)}. '
                  f'At selection: base={base/100:.2f}; travel={cost}; '
                  f'examined={examined}; feasible={feasible}; skipped by bound={skipped}. ')
        reason += (f'Stop bound={bound/100:.2f} >= incumbent={score/100:.2f}.'
                   if bound is not None else 'Frontier exhausted at selection.')
        return Action(kind, dest, reason, score, self.frontier.size, alternatives)
