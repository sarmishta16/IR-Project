"""Build the demo app's index from every processed split (train, val and test) -> data/index.pkl."""  # Module docstring

import json  # Reads the validated threshold
import sys  # Path setup
from pathlib import Path  # File paths

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir import SeenBeforeEngine  # noqa: E402  The engine
from phish_ir.corpus import load_jsonl  # noqa: E402  Loader

if __name__ == "__main__":  # Script entry point
    emails = [e for s in ("train", "val", "test") for e in load_jsonl(ROOT / "data" / "processed" / f"{s}.jsonl")]  # All splits
    engine = SeenBeforeEngine().build(emails)  # Build every index (reuses cached embeddings)
    th = ROOT / "results" / "thresholds.json"  # Threshold chosen on the validation split
    engine.threshold = json.loads(th.read_text())["ours"] if th.exists() else 0.5  # Use it when available
    engine.save(ROOT / "data" / "index.pkl")  # Save for the app
    print(f"Saved data/index.pkl with {len(emails)} emails, decision threshold {engine.threshold}")  # Report
