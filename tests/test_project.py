"""Regression checks for the frozen solver and shared evaluator."""
import random
import unittest
from collections import deque
import numpy as np
from solvers.classical import Classical, Buckets
from wikirace.environment import Environment
from wikirace.protocol import Action
from wikirace.runner import play, evaluate, summarize
from wikirace.oracle import reverse, distances
from wikirace.routing import KnownRoutes


class ProjectTests(unittest.TestCase):
    """Check legal movement, exact selection, split integrity and telemetry."""

    def setUp(self):
        """Build a directed toy graph with a misleading first branch."""
        self.g = {'A': ('B', 'C'), 'B': ('D',), 'C': ('T',), 'D': (), 'T': ()}
        self.vector = lambda _: np.array([1., 0.], dtype=np.float32)
        self.factory = lambda: Classical(self.vector)

    def test_oracle(self):
        """Distances respect direction and exclude unreachable articles."""
        self.assertEqual(distances(reverse(self.g), 'T'), {'T': 0, 'C': 1, 'A': 2})
        self.assertEqual(distances(reverse(self.g), 'A'), {'A': 0})

    def test_observation(self):
        """The player sees local links, not a graph, and cannot teleport."""
        e = Environment(self.g, 'A', 'T')
        self.assertEqual(e.observe().links, ('B', 'C'))
        self.assertFalse(hasattr(e.observe(), 'graph'))
        with self.assertRaises(ValueError):
            e.step(Action('click', 'T'))
        with self.assertRaises(ValueError):
            e.step(Action('back'))
        e.step(Action('click', 'B'))
        e.step(Action('back'))
        self.assertEqual(e.route, ['A', 'B', 'A'])
        self.assertEqual(e.clicks, 2)

    def test_game_and_budget(self):
        """A full game succeeds; a shorter budget is enforced."""
        r = play(self.g, 'A', 'T', self.factory)
        self.assertTrue(r['success'])
        self.assertEqual(r['route'][:3], ['A', 'B', 'D'])
        r = play(self.g, 'A', 'T', self.factory, max_clicks=2)
        self.assertFalse(r['success'])
        self.assertLessEqual(r['clicks'], 2)

    def test_buckets(self):
        """Pop and restore retain static priority and FIFO order."""
        b = Buckets()
        for p, v in [(4, 'x'), (2, 'y'), (2, 'z'), (8, 'w')]:
            b.push(p, v)
        a = [b.pop(), b.pop()]
        b.restore(a)
        self.assertEqual(b.min_priority(), 2)
        self.assertEqual([b.pop() for _ in range(4)], [(2, 'y'), (2, 'z'), (4, 'x'), (8, 'w')])
        self.assertEqual(b.mask, 0)

    def test_cross_edge(self):
        """A revealed direct link beats a longer tree route."""
        r = KnownRoutes({'A': ('B', 'C'), 'B': ('D',), 'C': ('D',)}, ('A', 'C'), 5)
        self.assertEqual(r.route('D'), [('click', 'D')])
        self.assertNotIn('hidden', r.distance)

    def test_history_router_against_exhaustive(self):
        """Compare shortest distances with explicit browser-stack BFS."""
        rng = random.Random(12)
        nodes = tuple('ABCDE')
        for _ in range(100):
            adj = {u: tuple(v for v in nodes if v != u and rng.random() < .4) for u in nodes}
            history = ['A']
            for _ in range(3):
                if not adj[history[-1]]:
                    break
                history.append(rng.choice(adj[history[-1]]))
            # Reveal only pages in history plus a random subset of others.
            adj = {u: vs for u, vs in adj.items() if u in history or rng.random() < .5}
            q = deque([(tuple(history), 0)])
            seen = {tuple(history)}
            expected = {}
            while q:
                stack, depth = q.popleft()
                expected.setdefault(stack[-1], depth)
                if depth == 5:
                    continue
                moves = [stack + (v,) for v in adj.get(stack[-1], ())]
                if len(stack) > 1:
                    moves.append(stack[:-1])
                for move in moves:
                    if move not in seen:
                        seen.add(move)
                        q.append((move, depth + 1))
            self.assertEqual(KnownRoutes(adj, tuple(history), 5).distance, expected)

    def test_exact_selection(self):
        """Disable pruning only in the reference; exact selection must agree."""
        class Exhaustive(Classical):
            def _select(self, obs):
                """Inspect every feasible entry, independently of pruning."""
                routes = KnownRoutes(self.adjacency, obs.history, obs.max_clicks - obs.clicks)
                popped, candidates = [], []
                while self.frontier.size:
                    p, v = self.frontier.pop()
                    if v in self.adjacency:
                        continue
                    popped.append((p, v))
                    if v in routes.distance:
                        c = routes.distance[v]
                        candidates.append((p + 100*c, p, v, c))
                if not candidates:
                    self.frontier.restore(popped)
                    return
                score, p, v, c = min(candidates, key=lambda x: x[0])
                self.frontier.restore([(b, n) for b, n in popped if n != v])
                self.plan.extend(routes.route(v))
                self.selected = (v, p, c, score, len(popped), 0, None, (), len(candidates))
        rng = random.Random(9)
        nrng = np.random.default_rng(9)
        nodes = [str(i) for i in range(15)]
        for _ in range(100):
            g = {u: tuple(v for v in nodes if v != u and rng.random() < .23) for u in nodes}
            vec = nrng.normal(size=(len(nodes), 8)).astype(np.float32)
            vec /= np.linalg.norm(vec, axis=1, keepdims=True)
            lookup = lambda u: vec[int(u)]
            a = play(g, '0', '14', lambda: Classical(lookup))
            b = play(g, '0', '14', lambda: Exhaustive(lookup))
            self.assertEqual(a['route'], b['route'])
            self.assertEqual(a['failure'], b['failure'])


    def test_metrics(self):
        """Memory replay and aggregate pruning counters are consistent."""
        task = dict(source='A', target='T', optimal=2, band='1-2')
        r = evaluate(self.g, task, self.factory)
        self.assertEqual(r['gap'], r['clicks'] - 2)
        self.assertGreater(r['peak_python_bytes'], 0)
        summary = summarize([r])
        self.assertEqual(summary['success_rate'], 1)
        w = summary['frontier_work']
        self.assertEqual(w['frontier_entries'], w['examined'] + w['pruned_by_bound'])


if __name__ == '__main__':
    unittest.main()
