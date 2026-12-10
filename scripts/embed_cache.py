"""Pre compute document embeddings in slices and save them as cache shards (lets big corpora be embedded in steps).

  python scripts/embed_cache.py data/processed/train.jsonl data/processed/val.jsonl data/processed/test.jsonl --start 0 --end 4000
"""  # Module docstring with usage

import argparse  # Command line parsing
import sys  # Path setup
import time  # Timing
from pathlib import Path  # File paths

import numpy as np  # Arrays

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir.corpus import load_jsonl  # noqa: E402  Loader
from phish_ir.semantic import CACHE_DIR, SemanticIndex, load_cache, text_key  # noqa: E402  Cache helpers

if __name__ == "__main__":  # Script entry point
    ap = argparse.ArgumentParser()  # Parser
    ap.add_argument("files", nargs="+")  # JSON Lines inputs
    ap.add_argument("--start", type=int, default=0)  # First text of this slice
    ap.add_argument("--end", type=int, default=None)  # One past the last text
    ap.add_argument("--backend", default="onnx", choices=["onnx", "sbert"])  # Neural backend
    args = ap.parse_args()  # Parse argv
    texts = [e.text for f in args.files for e in load_jsonl(f)]  # Every document text, in a fixed order
    texts = texts[args.start:args.end]  # This slice
    cache = load_cache(args.backend)  # Already done
    todo = list({text_key(t): t for t in texts if text_key(t) not in cache}.items())  # Unique missing texts
    idx = SemanticIndex(backend=args.backend)  # Encoder holder
    ok = idx._try_onnx() if args.backend == "onnx" else idx._try_sbert()  # Load the model
    idx.backend = args.backend  # Mark the backend
    if not ok:  # Model missing
        sys.exit("model not available")  # Stop
    t0 = time.time()  # Timer
    if todo:  # Something to do
        vecs = idx._encode([t for _, t in todo])  # Encode the slice
        CACHE_DIR.mkdir(parents=True, exist_ok=True)  # Cache folder
        out = CACHE_DIR / f"{args.backend}_{args.start:07d}.npz"  # Shard name
        np.savez(out, keys=np.array([k for k, _ in todo]), vecs=vecs)  # Save the shard
    print(f"slice {args.start}:{args.end} encoded {len(todo)} new texts in {time.time() - t0:.1f}s (total texts {len(texts)})")  # Report
