"""Run the proposal's evaluation on the processed split and save every result to results/*.json.

Steps (each one is quick, so they can be run separately):
  python scripts/run_experiments.py build                      # index the TRAIN split only -> data/engine_train.pkl
  python scripts/run_experiments.py retrieval --methods semantic bm25
  python scripts/run_experiments.py classification
  python scripts/run_experiments.py family
  python scripts/run_experiments.py clustering
  python scripts/run_experiments.py robustness
  python scripts/run_experiments.py mutation --methods semantic bm25
  python scripts/run_experiments.py latency
The notebook reads these files, so it opens instantly; set RERUN = True in it to recompute.
"""  # Module docstring with usage

import argparse  # Command line parsing
import json  # Results files
import random  # Latency sampling
import sys  # Path setup
import time  # Timing
from pathlib import Path  # File paths

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir import SeenBeforeEngine  # noqa: E402  The engine
from phish_ir import evaluation as ev  # noqa: E402  Experiments
from phish_ir.corpus import load_jsonl  # noqa: E402  Loader

DATA = ROOT / "data" / "processed"  # Split files
RESULTS = ROOT / "results"  # Output folder
ENGINE_PATH = ROOT / "data" / "engine_train.pkl"  # Train only engine


def save(name: str, obj, merge: bool = False) -> None:  # Write (or merge into) results/<name>.json
    RESULTS.mkdir(exist_ok=True)  # Create the folder
    path = RESULTS / f"{name}.json"  # File path
    if merge and path.exists():  # Add methods to an existing table
        old = json.loads(path.read_text())  # Previous content
        old.update(obj)  # Merge top level keys
        obj = old  # Use the merged object
    path.write_text(json.dumps(obj, indent=2, default=str))  # Save
    print(json.dumps(obj, indent=2, default=str)[:3000])  # Show


def main() -> None:  # Dispatch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # Parser
    ap.add_argument("step")  # Which experiment
    ap.add_argument("--methods", nargs="+", default=["semantic", "bm25"])  # Retrieval methods
    ap.add_argument("--n", type=int, default=500)  # Queries per experiment
    ap.add_argument("--semantic", default="auto")  # Semantic backend for build
    args = ap.parse_args()  # Parse argv
    t0 = time.time()  # Timer
    train, test = load_jsonl(DATA / "train.jsonl"), load_jsonl(DATA / "test.jsonl")  # Splits
    if args.step == "build":  # Index the training split
        eng = SeenBeforeEngine(semantic_backend=args.semantic).build(train)  # Build
        eng.save(ENGINE_PATH)  # Save
        print(f"saved {ENGINE_PATH} in {time.time() - t0:.0f}s")  # Report
        return  # Done
    eng = SeenBeforeEngine.load(ENGINE_PATH)  # Load the train only engine
    if args.step == "retrieval":  # Task 1
        r = ev.retrieval_eval(eng, test, methods=args.methods, n_queries=args.n)  # Run
        save("retrieval", {"n_queries": r["n_queries"], **r["table"]}, merge=True)  # Merge per method
    elif args.step == "classification":  # Task 2
        val = load_jsonl(DATA / "val.jsonl")  # Validation split for threshold tuning
        r = ev.classification_eval(eng, train, test, val=val)  # Run on the whole test set
        save("classification", r["table"])  # Metrics table
        save("thresholds", r["thresholds"])  # Chosen on validation; the engine uses thresholds["ours"]
        eng.threshold = r["thresholds"]["ours"]  # Store the validated threshold in the engine
        eng.save(ENGINE_PATH)  # So later steps and the app use it
        save("predictions", r["predictions"])  # Per email rows for error analysis
        import pickle  # Save fitted baselines for the robustness step
        with open(ROOT / "data" / "baselines.pkl", "wb") as fh:  # Binary file
            pickle.dump({"nb": r["nb"], "kw": r["kw"], "nb_threshold": r["thresholds"]["nb"]}, fh)  # Both baselines
    elif args.step == "family":  # Task 3 metric
        save("family", ev.family_eval(eng, test, n_queries=args.n))  # Run and save
    elif args.step == "clustering":  # Component 6 check
        save("clustering", ev.clustering_check(eng))  # Run and save
    elif args.step == "robustness":  # Main claim
        import pickle  # Load the baselines fitted in the classification step
        with open(ROOT / "data" / "baselines.pkl", "rb") as fh:  # Binary file
            b = pickle.load(fh)  # Both baselines
        save("robustness", ev.robustness_eval(eng, test, b["nb"], b["kw"], n_queries=args.n, nb_threshold=b["nb_threshold"]))  # Run and save
    elif args.step == "mutation":  # Extra: robustness of each retrieval model by mutation strength
        r = ev.variant_retrieval(eng, n_queries=args.n, methods=args.methods)  # Run
        save("mutation", {f"{s}|{m}": v for (s, m), v in r.items()}, merge=True)  # Flatten keys for JSON
    elif args.step == "latency":  # Efficiency
        qs = random.Random(1).sample(test, min(50, len(test)))  # Sample queries
        lat = {}  # method -> ms per query
        for m in ["semantic", "bm25", "tfidf", "minhash", "indicators", "hybrid"]:  # Each method
            t = time.time()  # Start
            for q in qs:  # Each query
                eng.rank(q, method=m, k=5)  # Run it
            lat[m] = round((time.time() - t) * 1000 / len(qs), 1)  # Mean ms
        t = time.time()  # Full answer timing
        for q in qs[:20]:  # Fewer queries, the full path is heavier
            eng.check(q.body, subject=q.subject, sender=q.sender)  # Label, family, matches
        lat["full answer (check)"] = round((time.time() - t) * 1000 / 20, 1)  # Mean ms
        save("latency", lat)  # Save
    print(f"{args.step} took {time.time() - t0:.0f}s")  # Runtime


if __name__ == "__main__":  # Script entry point
    main()  # Run
