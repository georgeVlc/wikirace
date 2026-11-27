"""Privileged dataset loader. Never imported by player modules."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import tarfile
import shutil

URL = 'https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz'


def fetch(root: Path):
    """Download the official archive and extract only the required TSV files."""
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'wikispeedia_paths-and-graph.tar.gz'
    if not archive.exists():
        tmp = archive.with_suffix('.part')
        with urlopen(URL, timeout=60) as src, tmp.open('wb') as dst:
            shutil.copyfileobj(src, dst)
        tmp.replace(archive)
    # Extract ONLY the two needed files, never arbitrary tar paths.
    with tarfile.open(archive, 'r:gz') as tf:
        for name in ('articles.tsv', 'links.tsv'):
            members = [m for m in tf.getmembers() if m.isfile() and Path(m.name).name == name]
            if len(members) != 1:
                raise ValueError(f'Expected exactly one {name}')
            with tf.extractfile(members[0]) as src, (root / name).open('wb') as dst:
                shutil.copyfileobj(src, dst)
    print('Archive SHA-256:', hashlib.sha256(archive.read_bytes()).hexdigest())


def rows(path):
    """Yield non-comment tab-separated records without modifying raw article IDs."""
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if line and not line.startswith('#'):
                yield line.split('\t')


def load(root: Path):
    # Keep raw URL-encoded IDs intact; decode only for display / title scoring.
    """Load sorted directed adjacency, deduplicating links and removing self-loops."""
    nodes = {r[0] for r in rows(root / 'articles.tsv')}
    adj = {n: set() for n in nodes}
    dropped = 0
    for r in rows(root / 'links.tsv'):
        if len(r) != 2:
            raise ValueError(f'Unexpected links row: {r}')
        u, v = r
        if u not in adj or v not in adj:
            raise ValueError(f'Unknown link endpoint: {r}')
        if u == v or v in adj[u]:
            dropped += 1
        else:
            adj[u].add(v)
    graph = {u: tuple(sorted(vs)) for u, vs in sorted(adj.items())}
    print(f'Loaded {len(graph):,} articles; {sum(map(len, graph.values())):,} unique non-self links; removed {dropped} self/duplicate rows.')
    return graph


def fingerprint(graph):
    """Hash canonical adjacency to detect changes to the frozen dataset."""
    h = hashlib.sha256()
    for u in sorted(graph):
        h.update((u + '\t' + '\t'.join(graph[u]) + '\n').encode())
    return h.hexdigest()


def induced(graph, nodes):
    """Return a directed subgraph containing only the allowed articles."""
    nodes = set(nodes)
    return {u: tuple(v for v in graph[u] if v in nodes) for u in sorted(nodes)}
