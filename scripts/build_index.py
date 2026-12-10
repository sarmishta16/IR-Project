"""Build and save the search index from one or more data sources.

Examples:
  python scripts/build_index.py                                   # bundled sample only
  python scripts/build_index.py --data data/raw/kaggle/Nazario.csv data/raw/kaggle/SpamAssassin.csv --limit 3000
  python scripts/build_index.py --data data/raw/nazario/phishing-2024.mbox --label phish
  python scripts/build_index.py --data data/raw/spamassassin/easy_ham --label ham --semantic sbert
"""  # Module docstring with examples

import argparse  # Command line parsing
import sys  # Path setup
from pathlib import Path  # File paths

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir.corpus import load_any  # noqa: E402  Format aware loader
from phish_ir.engine import SeenBeforeEngine  # noqa: E402  The engine

DEFAULT_DATA = ROOT / "data" / "sample" / "emails.jsonl"  # Bundled sample
DEFAULT_OUT = ROOT / "data" / "index.pkl"  # Where the app looks for the index


def main() -> None:  # Script logic
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # Parser
    ap.add_argument("--data", nargs="+", default=[str(DEFAULT_DATA)], help="jsonl, csv, mbox files or eml folders")  # Inputs
    ap.add_argument("--label", default="unknown", help="label for mbox or eml folders (phish or ham)")  # Label for unlabeled formats
    ap.add_argument("--limit", type=int, default=None, help="max emails per source")  # Size cap per source
    ap.add_argument("--semantic", default="auto", choices=["auto", "sbert", "lsa"])  # Semantic backend
    ap.add_argument("--out", default=str(DEFAULT_OUT))  # Output file
    args = ap.parse_args()  # Parse argv

    emails, seen_text = [], set()  # Collected emails and exact duplicate filter
    for path in args.data:  # Each source
        batch = load_any(path, label=args.label, limit=args.limit) if not path.endswith((".jsonl", ".csv")) \
            else load_any(path, limit=args.limit)  # CSV and JSONL carry their own labels
        kept = 0  # Count after de duplication
        for e in batch:  # Each email
            key = e.text.strip().lower()  # Exact text key
            if len(key) < 20 or key in seen_text:  # Skip empty bodies and exact duplicates
                continue  # Next email
            seen_text.add(key)  # Remember the text
            emails.append(e)  # Keep the email
            kept += 1  # Count it
        print(f"{path}: loaded {len(batch)}, kept {kept}")  # Per source summary

    engine = SeenBeforeEngine(semantic_backend=args.semantic).build(emails)  # Build every index
    engine.save(args.out)  # Persist
    print(f"Saved index to {args.out}")  # Done


if __name__ == "__main__":  # Script entry point
    main()  # Run
