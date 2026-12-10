"""Data pipeline from the proposal: load, clean, de duplicate, balance, assign scam families, split by time.

Each --source is PATH:ROLE where ROLE is
  phish       every email in the source is phishing (Phishing Pot folder, Nazario mbox)
  ham         every email is legitimate (Enron maildir, SpamAssassin easy_ham folder)
  phish_only  labelled CSV, keep only phishing rows
  ham_only    labelled CSV, keep only legitimate rows (Enron.csv, SpamAssassin.csv: their spam is not phishing)

Example (the full proposal setup):
  python scripts/prepare_data.py \
    --source data/raw/phishing_pot/email:phish data/raw/kaggle/Nazario.csv:phish_only \
             data/raw/kaggle/Enron.csv:ham_only data/raw/kaggle/SpamAssassin.csv:ham_only \
    --max-per-source 8000 --ham-ratio 1.0
Writes data/processed/{train,val,test}.jsonl and data/processed/summary.json
"""  # Module docstring with usage

import argparse  # Command line parsing
import json  # Summary output
import random  # Sampling for balance
import sys  # Path setup
import time  # Timing
from collections import Counter  # Counting
from pathlib import Path  # File paths

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir.corpus import load_any, load_eml_dir, load_mbox, save_jsonl  # noqa: E402  Loaders and writer
from phish_ir.families import assign_families  # noqa: E402  Scam family labels
from phish_ir.minhash import MinHashLSH  # noqa: E402  Near duplicate removal


def load_source(spec: str, limit: int, rng: random.Random) -> list:  # Load one PATH:ROLE source
    path, role = spec.rsplit(":", 1)  # Split off the role
    p = Path(path)  # Path object
    label = "phish" if role.startswith("phish") else "ham"  # Class implied by the role
    if p.is_dir():  # Folder of single messages
        emails = load_eml_dir(p, label=label, source=p.parent.name if p.name == "email" else p.name)  # Name Phishing Pot sensibly
    elif p.suffix in (".csv", ".jsonl"):  # Labelled table
        emails = load_any(p)  # Labels come from the file
    else:  # mbox
        emails = load_mbox(p, label=label)  # Label from the role
    if role in ("phish_only", "ham_only"):  # Keep one class from a labelled file
        emails = [e for e in emails if e.label == label]  # Filter by class
    else:  # Every email has the role's class
        for e in emails:  # Each email
            e.label = label  # Force the label
    if limit and len(emails) > limit:  # Cap very large sources
        emails = sorted(emails, key=lambda e: e.date)[-limit:] if role.startswith("phish") else rng.sample(emails, limit)  # Newest phishing, random ham
    print(f"{spec}: {len(emails)} {label}")  # Report
    return emails  # Loaded emails


def near_dedupe(emails, threshold: float) -> list:  # Drop near identical copies, keeping the oldest
    lsh, kept = MinHashLSH(), []  # Fresh index and output
    for e in sorted(emails, key=lambda e: e.date):  # Oldest first
        hits = lsh.query(e.text, k=1, exhaustive_fallback=False)  # Closest already kept email
        if hits and hits[0][1] >= threshold:  # Practically the same text
            continue  # Drop the copy
        lsh.add(e.doc_id, e.text)  # Keep and index it
        kept.append(e)  # Output
    return kept  # De duplicated list


def split_by_time(emails, test_frac: float, val_frac: float, rng: random.Random) -> dict:  # Proposal step 6
    """Phishing: within each family the newest emails go to test, the next newest to validation.
    Singleton families go to test with probability test_frac (they become unseen campaigns).
    Legitimate mail: newest test_frac to test, next val_frac to validation."""  # Docstring
    splits = {"train": [], "val": [], "test": []}  # Output buckets
    fams = {}  # family -> emails
    for e in emails:  # Group phishing by family
        if e.label == "phish":  # Only phishing has families
            fams.setdefault(e.campaign_id, []).append(e)  # Add to its family
    for members in fams.values():  # Each family
        members.sort(key=lambda e: e.date)  # Oldest first
        n = len(members)  # Family size
        if n == 1:  # Singleton
            splits["test" if rng.random() < test_frac else "train"].append(members[0])  # Random side
            continue  # Next family
        n_test = max(1, round(n * test_frac))  # At least one test email
        n_val = round(n * val_frac) if n >= 5 else 0  # Validation only for bigger families
        splits["test"] += members[n - n_test:]  # Newest
        splits["val"] += members[n - n_test - n_val:n - n_test]  # Next newest
        splits["train"] += members[:n - n_test - n_val]  # The rest
    ham = sorted((e for e in emails if e.label != "phish"), key=lambda e: (e.date, rng.random()))  # Time order, random tie break
    n = len(ham)  # Legitimate count
    n_test, n_val = round(n * test_frac), round(n * val_frac)  # Split sizes
    splits["test"] += ham[n - n_test:]  # Newest legitimate mail
    splits["val"] += ham[n - n_test - n_val:n - n_test]  # Next newest
    splits["train"] += ham[:n - n_test - n_val]  # The rest
    return splits  # Three lists


def main() -> None:  # Pipeline
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # Parser
    ap.add_argument("--source", nargs="+", required=True, help="PATH:ROLE entries")  # Inputs
    ap.add_argument("--max-per-source", type=int, default=8000)  # Cap per source
    ap.add_argument("--ham-ratio", type=float, default=1.0, help="legitimate emails per phishing email")  # Balance
    ap.add_argument("--near-dup", type=float, default=0.95, help="Jaccard above which a copy is dropped")  # Dedupe threshold
    ap.add_argument("--test-frac", type=float, default=0.2)  # Test share
    ap.add_argument("--val-frac", type=float, default=0.1)  # Validation share
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))  # Output folder
    ap.add_argument("--seed", type=int, default=42)  # Reproducibility
    args = ap.parse_args()  # Parse argv
    rng = random.Random(args.seed)  # Seeded generator
    t0 = time.time()  # Timer

    emails = [e for spec in args.source for e in load_source(spec, args.max_per_source, rng)]  # Step 1: parse every source
    emails = [e for e in emails if len(e.body.strip()) >= 30]  # Drop emails with an empty or near empty body
    today = time.strftime("%Y-%m-%dT%H:%M:%S")  # Current time as an ISO string
    for e in emails:  # Spoofed future dates would distort the time based split
        if e.date > today:  # Date in the future
            e.date = ""  # Treat as unknown
    n_phish = sum(e.label == "phish" for e in emails)  # Phishing count before cleaning
    ham_all = [e for e in emails if e.label != "phish"]  # Legitimate emails
    if len(ham_all) > 2 * n_phish * args.ham_ratio:  # Far more ham than needed: subsample early to save time
        keep = set(id(e) for e in rng.sample(ham_all, int(2 * n_phish * args.ham_ratio)))  # Random subset, twice the final need
        emails = [e for e in emails if e.label == "phish" or id(e) in keep]  # Apply
    seen, uniq = set(), []  # Step 3a: exact duplicates
    for e in emails:  # Each email
        key = " ".join(e.text.lower().split())  # Whitespace insensitive key
        if key not in seen:  # First time seen
            seen.add(key)  # Remember
            uniq.append(e)  # Keep
    print(f"after exact dedupe: {len(uniq)} (was {len(emails)})")  # Report
    phish = near_dedupe([e for e in uniq if e.label == "phish"], args.near_dup)  # Step 3b: near duplicates within phishing
    ham = near_dedupe([e for e in uniq if e.label != "phish"], args.near_dup)  # And within legitimate mail
    print(f"after near dedupe: {len(phish)} phish, {len(ham)} ham")  # Report
    cap = int(len(phish) * args.ham_ratio)  # Step 4: balance
    if len(ham) > cap:  # Too many legitimate emails
        ham = rng.sample(ham, cap)  # Random subset
    assign_families(phish)  # Step 5: scam family ids
    splits = split_by_time(phish + ham, args.test_frac, args.val_frac, rng)  # Step 6: time based split
    out = Path(args.out)  # Output folder
    for name, rows in splits.items():  # Each split
        save_jsonl(rows, out / f"{name}.jsonl")  # Write it
    sizes = Counter(e.campaign_id for e in phish)  # Family sizes
    train_fams = {t.campaign_id for t in splits["train"] if t.label == "phish"}  # Families present in training
    summary = {  # Statistics for the report
        "sources": dict(Counter(e.source for e in phish + ham)),  # Emails per source
        "labels": {"phish": len(phish), "ham": len(ham)},  # Class balance
        "splits": {k: dict(Counter(e.label for e in v)) for k, v in splits.items()},  # Split composition
        "families": {"total": len(sizes), "singletons": sum(1 for c in sizes.values() if c == 1),  # Family counts
                     "multi_member": sum(1 for c in sizes.values() if c > 1), "largest": sizes.most_common(5)},  # Bigger families
        "test_queries_with_family_in_train": sum(1 for e in splits["test"] if e.label == "phish" and  # Retrieval queries
                                                 e.campaign_id in train_fams),  # with a seen family
        "seconds": round(time.time() - t0, 1),  # Runtime
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))  # Save the summary
    print(json.dumps(summary, indent=2))  # Show it


if __name__ == "__main__":  # Script entry point
    main()  # Run
