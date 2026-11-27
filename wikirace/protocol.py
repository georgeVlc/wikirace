"""Public player interface. No graph, oracle, labels, or data paths."""
from dataclasses import dataclass
from urllib.parse import unquote


def display(raw):
    """Decode a raw article ID for display and title embeddings."""
    return unquote(raw).replace('_', ' ')


@dataclass(frozen=True)
class Observation:
    current: str
    target: str
    links: tuple[str, ...]
    history: tuple[str, ...]  # browser stack, not the complete action log
    clicks: int
    max_clicks: int


@dataclass(frozen=True)
class Action:
    kind: str  # click, back, stop
    destination: str | None = None
    reason: str = ''
    priority: int | None = None
    frontier_size: int = 0
    alternatives: tuple[tuple[str, int], ...] = ()
