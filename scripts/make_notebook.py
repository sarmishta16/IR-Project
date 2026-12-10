"""Generate notebooks/evaluation.ipynb, laid out to follow the proposal's evaluation plan."""  # Module docstring

from pathlib import Path  # File paths

import nbformat as nbf  # Notebook file format library

nb = nbf.v4.new_notebook()  # Empty notebook
md = nbf.v4.new_markdown_cell  # Shortcut for markdown cells
code = nbf.v4.new_code_cell  # Shortcut for code cells

nb.cells = [
md("""# Phishing "Have I Seen This Before?" Engine: Evaluation

This notebook follows the evaluation plan in the proposal. Every task is compared against its baseline on the same held out test set.

| Task | Our method | Baseline | Metrics |
|---|---|---|---|
| 1. Similarity retrieval | Sentence embeddings (all-MiniLM-L6-v2) + cosine | BM25 keyword search | Precision@5, MRR |
| 2. Classification | Logistic regression on embeddings + k nearest neighbour vote | TF IDF + Naive Bayes | Accuracy, precision, recall, F1 |
| 3. Scam family matching | Embedding neighbours (families checked by clustering) | Group by sender domain only | Share of top 5 from the correct family |
| Robustness | Full system | Keyword filter | Detection rate on reworded scams |

**Relevance:** a retrieved email is relevant if it belongs to the same scam family as the query.

The results were computed by `scripts/run_experiments.py` and saved in `results/`, so this notebook opens instantly. Set `RERUN = True` to recompute everything (a few minutes)."""),
code("""# Setup
import sys, json                                         # Standard library helpers
from pathlib import Path                                 # File paths
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()  # Project root from notebooks/ or the root
sys.path.insert(0, str(ROOT))                            # Make phish_ir importable
import pandas as pd                                      # Tables
import matplotlib.pyplot as plt                          # Charts
pd.set_option("display.precision", 3)                    # Compact numbers
pd.set_option("display.max_colwidth", 80)                # Readable text columns
RERUN = False                                            # True recomputes every experiment from scratch
R = ROOT / "results"                                     # Saved results folder

if RERUN:                                                # Recompute everything with the same script used for the saved results
    import subprocess                                    # Run the experiment script
    for step in ["build", "retrieval", "classification", "family", "clustering", "robustness", "mutation", "latency"]:  # Every step
        args = [sys.executable, str(ROOT / "scripts" / "run_experiments.py"), step]  # Command
        if step in ("retrieval", "mutation"):            # These take a method list
            args += ["--methods", "semantic", "bm25", "tfidf", "minhash", "hybrid"]  # All retrieval models
        subprocess.run(args, check=True)                 # Run it

load = lambda name: json.loads((R / f"{name}.json").read_text())  # Read one results file"""),
md("""## Data

Phishing Pot (recent real phishing, 2019 to 2025) is the phishing source; Enron and SpamAssassin are the legitimate sources. The pipeline (`scripts/prepare_data.py`) follows the proposal's six preparation steps: parse; strip HTML, signatures and quoted replies; remove exact and near duplicates; balance the classes; assign scam family IDs by shared sender domain, shared link domain or near identical template; split by time so each family's newest emails are in the test set."""),
code("""# Corpus and split statistics
summary = json.loads((ROOT / "data" / "processed" / "summary.json").read_text())   # Written by prepare_data.py
display(pd.DataFrame(summary["splits"]).T.rename_axis("split"))                      # Emails per split and class
display(pd.Series(summary["sources"], name="emails").to_frame())                    # Emails per source
fam = summary["families"]                                                           # Family statistics
print(f"Scam families: {fam['total']} ({fam['multi_member']} with 2+ emails, {fam['singletons']} singletons)")  # Family counts
print(f"Test phishing emails whose family is in the training index: {summary['test_queries_with_family_in_train']}")  # Answerable queries"""),
md("""## Task 1: similarity retrieval

Queries are held out test phishing emails whose family exists in the training index. The training index never contains the test emails."""),
code("""# Task 1 results
ret = load("retrieval")                                                              # Saved results
n = ret.pop("n_queries")                                                             # Number of queries
t1 = pd.DataFrame(ret).T[["P@1", "P@5", "MRR", "MAP", "nDCG@10"]].sort_values("P@5", ascending=False)  # Metrics table
t1.index = [f"{m} (ours)" if m == "semantic" else f"{m} (baseline)" if m == "bm25" else m for m in t1.index]  # Mark ours and the baseline
print(f"{n} queries"); t1                                                            # Show"""),
code("""# Chart: Precision@5 and MRR per method
ax = t1[["P@5", "MRR"]].sort_values("P@5").plot.barh(figsize=(8, 3.5))             # Horizontal bars
ax.set_xlim(0, 1); ax.set_title("Task 1: retrieval on held out phishing"); plt.tight_layout(); plt.show()  # Format"""),
md("""## Task 2: classification (phishing vs legitimate)"""),
code("""# Task 2 results
t2 = pd.DataFrame(load("classification")).T                                         # Metrics per system
t2"""),
md("""### Error analysis

False positives are legitimate emails flagged as phishing; false negatives are phishing emails our system missed."""),
code("""# Error analysis from the saved per email predictions
pred = pd.DataFrame(load("predictions"))                                             # One row per test email
t = load("thresholds")["ours"]                                                       # Decision threshold chosen on validation
fp = pred[(pred.label == "ham") & (pred.p_ours >= t)].sort_values("p_ours", ascending=False)    # Legitimate flagged
fn = pred[(pred.label == "phish") & (pred.p_ours < t)].sort_values("p_ours")                    # Phishing missed
print(f"Threshold {t}   False positives: {len(fp)}   False negatives: {len(fn)}")    # Counts
display(fp[["source", "subject", "p_ours", "p_nb"]].head(10))                         # Worst false positives
display(fn[["source", "subject", "p_ours", "p_nb"]].head(15))                         # Worst false negatives"""),
md("""## Task 3: scam family matching and the clustering check"""),
code("""# Task 3 results
pd.Series(load("family"), name="value").to_frame()                                   # Proposal metric for ours vs baseline"""),
code("""# Clustering module: do embedding clusters agree with the heuristic family labels?
pd.Series(load("clustering"), name="value").to_frame()                               # ARI, NMI, homogeneity, completeness"""),
md("""## Robustness test (the project's main claim)

Each held out phishing email is rewritten: the brand is swapped (for example Microsoft becomes DocuSign), key sentences are reworded and reordered, and the sender and every link move to fresh domains. A meaning based system should still catch them; an exact match keyword or blocklist filter should not."""),
code("""# Robustness results
rob = load("robustness")                                                             # Saved results
t4 = pd.DataFrame(rob["table"])                                                      # Systems x settings
print(f"{rob['n']} phishing emails and their rewritten variants"); display(t4)        # Table
ax = t4.drop("family still matched").plot.bar(figsize=(8, 3.5), rot=0)               # Detection rates before and after
ax.set_ylim(0, 1.05); ax.set_ylabel("detection rate"); ax.set_title("Detection before and after rewriting"); plt.tight_layout(); plt.show()  # Format
pd.DataFrame(rob["examples"], columns=["original subject", "rewritten subject"])     # A few examples"""),
md("""## Extra: each retrieval model as the rewriting gets heavier"""),
code("""# MRR of finding the original email as mutation strength grows
mut = load("mutation")                                                               # Saved results
rows = [{"strength": k.split("|")[0], "method": k.split("|")[1], **v} for k, v in mut.items()]  # Unflatten keys
m = pd.DataFrame(rows).pivot(index="method", columns="strength", values="MRR")[["light", "medium", "heavy"]]  # Table
display(m.sort_values("heavy", ascending=False))                                     # Show
ax = m.T.plot(marker="o", figsize=(8, 3.5)); ax.set_ylim(0, 1.05); ax.set_ylabel("MRR"); ax.legend(bbox_to_anchor=(1, 1)); plt.tight_layout(); plt.show()  # Chart"""),
md("""## Efficiency"""),
code("""# Average milliseconds per query on the training index
pd.Series(load("latency"), name="ms per query").to_frame()                           # Latency table"""),
md("""## Findings and caveats for the report

**What the results support**
* **Task 1:** semantic retrieval beats the BM25 baseline on Precision@5 and MRR. The hybrid (semantic plus lexical, near duplicate and indicator signals, fused with reciprocal rank fusion) is best overall.
* **Task 2:** the embedding classifier with the neighbour vote has the best F1, ahead of TF IDF + Naive Bayes and both filters. Thresholds were tuned on the validation split only.
* **Robustness:** the classic keyword + blocklist filter catches **none** of the rewritten emails once the sender and links change, while the full system still detects about 93% of them. This is the proposal's main claim, and it holds.

**What the results do not support, and why**
* **Exact phrase signatures stay strong.** The stronger exact match filter (it learns every 5 word phrase that appears in training phishing and never in legitimate mail) still catches the rewritten emails. Our automatic rewriting changes about a third of the 5 word phrases on average (see `mean_5gram_overlap_original_vs_variant`), and Phishing Pot emails share a lot of footer and template text that rewriting does not touch. A stronger paraphraser (for example an LLM) would make this test harder for every exact match method.
* **Lexical methods find lightly rewritten copies easily.** In the mutation experiment BM25 and TF IDF rank the original first every time, while semantic search does it about 83% of the time; meaning based search pays off at the family level (Task 1), not for near copies.
* **The sender domain baseline wins on Task 3 partly by construction.** Family labels were built from shared sender domains, shared link domains and near identical templates (proposal step 5), so a baseline that groups by sender domain is partly reading the answer key. Say this in the report, or rebuild the families from templates only for a fair comparison.
* **One real campaign can be split into several family ids.** Families are capped at 300 emails so that a few shared domains cannot chain unrelated campaigns together, which splits the biggest spam operations; the clustering check (NMI about 0.64, ARI about 0.09) shows the labels are only partly consistent with the embedding space. The proposal's fallback (hand check 100 families) is worth doing.
* **Old ham makes classification easier than it should be.** Legitimate mail is from 1999 to 2005 and phishing is from 2019 to 2025, so era and style help the classifiers. The newest SpamAssassin newsletters were the main false positives before the threshold was tuned.
* **Nazario is missing.** It was not reachable from the build machine; Phishing Pot is the only phishing source. Add Nazario with one more `--source` in `prepare_data.py`.
* **Phishing Pot includes spam** (casino, loan, pharmacy offers) as well as credential phishing; it is all real malicious mail, but name it as such."""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}  # Default kernel
out = Path(__file__).resolve().parents[1] / "notebooks" / "evaluation.ipynb"  # Output path
nbf.write(nb, out)  # Write the notebook
print(f"Wrote {out}")  # Confirm
