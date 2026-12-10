"""Build a compact, versioned semantic index; requires OPENAI_API_KEY."""
import json
import os
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from semantic import embed, fingerprint, MODEL, DIMENSIONS


def main():
    root = Path(__file__).resolve().parents[1]
    topics = json.loads((root / 'data/topics.json').read_text())['topics']
    key = os.environ['OPENAI_API_KEY']
    batches = [[t['tag'][:1000] for t in topics[i:i+128]] for i in range(0,len(topics),128)]
    cache = root / '.cache' / 'embeddings' / fingerprint(topics)
    cache.mkdir(parents=True, exist_ok=True)
    def compute(index, batch):
        path = cache / f'{MODEL}-{DIMENSIONS}-{index}.npy'
        if path.exists():
            values = np.load(path, allow_pickle=False)
            if values.shape == (len(batch), DIMENSIONS) and np.isfinite(values).all():
                return values
        for attempt in range(3):
            try:
                values = embed(batch, key)
                np.save(path, values)
                return values
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(compute, index, batch) for index,batch in enumerate(batches)]
        matrices = []
        for i, future in enumerate(futures):
            matrices.append(future.result())
            if (i+1) % 20 == 0: print(f'Embedded {i+1}/{len(batches)} batches', flush=True)
    vectors = np.concatenate(matrices).astype(np.float16)
    np.savez_compressed(root / 'data/embeddings.npz', vectors=vectors, fingerprint=fingerprint(topics), model=MODEL, dimensions=DIMENSIONS)
    print(json.dumps({'topics':len(topics),'dimensions':DIMENSIONS,'model':MODEL,'bytes':(root/'data/embeddings.npz').stat().st_size}))

if __name__ == '__main__': main()
