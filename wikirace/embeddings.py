"""Frozen, title-only semantic features. No graph topology or distance labels."""
from hashlib import sha256
from pathlib import Path
import json

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = 'c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
DIMENSION = 384


class TitleEmbeddings:
    """Lookup-only API; never provides nearest-neighbor search over hidden titles."""
    def __init__(self, path, expected_titles):
        """Validate cache identity, article coverage, vector shape and normalization."""
        import numpy as np
        path = Path(path)
        with np.load(path, allow_pickle=False) as f:
            ids = f['ids'].tolist()
            vectors = f['vectors']
            metadata = json.loads(f['metadata'].item())
        if ids != sorted(set(expected_titles)):
            raise ValueError('Embedding cache does not match this split\'s article IDs')
        expected = {'model': MODEL, 'revision': REVISION, 'input': 'decoded_title',
                    'normalized': True, 'dimension': DIMENSION}
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError('Incompatible embedding cache metadata')
        if (vectors.shape != (len(ids), DIMENSION) or vectors.dtype != np.float32
                or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4, rtol=0)):
            raise ValueError('Expected finite, unit-normalized float32 embeddings')
        vectors.flags.writeable = False
        self._vectors = vectors
        self._index = {u: i for i, u in enumerate(ids)}
        self.info = {**metadata, 'sha256': sha256(path.read_bytes()).hexdigest(),
                     'count': len(ids), 'vector_bytes': vectors.nbytes}

    def lookup(self, article):
        """Return a read-only vector for a supplied article ID."""
        return self._vectors[self._index[article]]
