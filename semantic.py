"""Versioned dense retrieval with deterministic lexical fallback."""
import hashlib
import json
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = 'text-embedding-3-small'
DIMENSIONS = 256
INDEX = Path(__file__).with_name('data') / 'embeddings.npz'


def fingerprint(topics):
    return hashlib.sha256(json.dumps([t['tag'] for t in topics], ensure_ascii=False).encode()).hexdigest()


def embed(texts, key):
    request = urllib.request.Request('https://api.openai.com/v1/embeddings', data=json.dumps({'model': MODEL, 'dimensions': DIMENSIONS, 'input': texts, 'encoding_format': 'float'}).encode(), headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    records = sorted(payload['data'], key=lambda row: row['index'])
    vectors = np.asarray([row['embedding'] for row in records], dtype=np.float32)
    if vectors.shape != (len(texts), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError('Invalid embedding response')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Zero embedding')
    return vectors / norms


@lru_cache(maxsize=1)
def load_index():
    with np.load(INDEX, allow_pickle=False) as index:
        if str(index['model']) != MODEL:
            raise ValueError('Embedding model mismatch')
        matrix = index['vectors'].astype(np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != DIMENSIONS or not np.isfinite(matrix).all():
            raise ValueError('Invalid vector index')
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        return matrix, str(index['fingerprint'])


@lru_cache(maxsize=128)
def query_vector(query, key):
    return embed([query], key)[0]


def similarities(topics, query, key):
    if not key or not INDEX.exists():
        return None
    matrix, digest = load_index()
    if digest != fingerprint(topics) or len(matrix) != len(topics):
        raise ValueError('Stale vector index; rebuild after changing topics')
    vector = query_vector(query, key)
    return dict(zip((t['tag'] for t in topics), (float(v) for v in matrix @ vector)))
