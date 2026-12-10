"""Convert a folder of raw email files into JSON Lines, optionally one slice at a time (for very large folders).

  python scripts/eml_to_jsonl.py data/raw/phishing_pot/email data/raw/phishing_pot.jsonl --label phish --source phishing_pot --start 0 --end 3000
"""  # Module docstring with usage

import argparse  # Command line parsing
import json  # Writing JSON Lines
import sys  # Path setup
from pathlib import Path  # File paths

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir.preprocess import parse_raw_email  # noqa: E402  RFC 822 parser

SKIP = {".md", ".cff", ".png", ".jpg", ".asc", ".sig", ".py", ".json", ".js"}  # Non email files to ignore

if __name__ == "__main__":  # Script entry point
    ap = argparse.ArgumentParser()  # Parser
    ap.add_argument("folder")  # Input folder
    ap.add_argument("out")  # Output JSON Lines file (appended to)
    ap.add_argument("--label", required=True)  # phish or ham
    ap.add_argument("--source", required=True)  # Corpus name
    ap.add_argument("--start", type=int, default=0)  # First file index of this slice
    ap.add_argument("--end", type=int, default=None)  # One past the last file index
    args = ap.parse_args()  # Parse argv
    files = sorted(p for p in Path(args.folder).rglob("*") if p.is_file() and p.suffix.lower() not in SKIP)  # Stable order
    chunk = files[args.start:args.end]  # This slice
    ok = 0  # Parsed count
    with open(args.out, "a", encoding="utf-8") as fh:  # Append so slices accumulate
        for f in chunk:  # Each file
            try:  # Real world mail can be malformed
                e = parse_raw_email(f.read_text(encoding="utf-8", errors="ignore"), doc_id=f"{args.source}-{f.stem}",  # Parse
                                    label=args.label, source=args.source)  # Metadata
                fh.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")  # Write one line
                ok += 1  # Count it
            except Exception as exc:  # Skip bad files
                print(f"skip {f.name}: {exc.__class__.__name__}")  # Report
    print(f"{args.folder} [{args.start}:{args.end}] -> {ok} emails of {len(files)} total files")  # Summary
