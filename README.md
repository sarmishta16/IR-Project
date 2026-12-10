# Phishing "Have I Seen This Before?" Engine

Information Retrieval and Web Search group project. A user pastes a suspicious email and gets the three answers promised in the proposal:

1. **Is it phishing?** A label (phishing or legitimate) with a confidence score.
2. **What does it look like?** The top 5 most similar known emails, each with a similarity percentage.
3. **Which campaign is it?** The scam family those matches belong to.

## Run the demo

**Easiest:** double click `Start Phishing Engine.command` in this folder. The first run creates a Python environment, installs the requirements and builds the search index (a few minutes); after that it starts in seconds and opens http://127.0.0.1:8000 in your browser. Close the Terminal window to stop it.

If macOS says it cannot verify the file, right click it, choose Open, then Open again.

**From a terminal instead:**

```bash
cd ~/Desktop/phishing-seen-before
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

In the app, **Load a reworded known scam** fills in a held out phishing email whose brand, wording, sender and links were all changed; **Load an unseen email** fills in a normal email. The answer key under the buttons says what the right result is.

## How the proposal maps to the code

| Proposal component | Where it is |
|---|---|
| 1. Data pipeline (parse, strip HTML, signatures and quoted replies, exact and near dedupe, balance, scam family ids, time based split) | `scripts/prepare_data.py`, `phish_ir/preprocess.py`, `phish_ir/families.py` |
| 2. Embedding model (all-MiniLM-L6-v2, run with onnxruntime, no PyTorch needed) | `phish_ir/semantic.py`, `models/all-MiniLM-L6-v2-onnx/` |
| 3. Vector index (cosine similarity; FAISS used automatically if installed) | `phish_ir/semantic.py` |
| 4. BM25 baseline (implemented from scratch, with TF IDF) | `phish_ir/lexical.py` |
| 5. Classifier (logistic regression on embeddings combined with a k nearest neighbour vote) | `phish_ir/classify.py` |
| 6. Clustering module (k means on embeddings, compared with the family labels) | `phish_ir/families.py` |
| 7. Demo interface (FastAPI web app) | `app/` |
| Baselines: TF IDF + Naive Bayes, keyword filter, group by sender domain | `phish_ir/classify.py`, `phish_ir/evaluation.py` |
| Robustness test (swap the brand, reword, replace sender and links) | `phish_ir/mutate.py`, `phish_ir/evaluation.py` |
| Evaluation, error analysis, charts | `notebooks/evaluation.ipynb`, results in `results/` |

Extras beyond the proposal: MinHash near duplicate search, URL and sender indicator matching, and a hybrid that fuses all signals with reciprocal rank fusion.

## Data used

| Dataset | Role | Emails after cleaning |
|---|---|---|
| Phishing Pot (GitHub, 2019 to 2025) | Phishing | 6,027 |
| Enron (Enron Spam version, ham only) | Legitimate | 4,031 |
| SpamAssassin public corpus (easy and hard ham) | Legitimate | 1,996 |

Balanced to 6,027 phishing and 6,027 legitimate. Split by time: train 8,519, validation 990, test 2,545. 1,819 scam families (489 with two or more emails). Nazario was not reachable from the machine that built the data; see "Adding Nazario" below.

## Results (held out test set)

**Task 1, retrieval** (500 test phishing queries; relevant = same scam family)

| Method | P@5 | MRR |
|---|---|---|
| Hybrid (all signals fused) | 0.258 | 0.479 |
| **Semantic embeddings (ours)** | **0.251** | **0.451** |
| BM25 (baseline) | 0.222 | 0.404 |

**Task 2, classification**

| System | Precision | Recall | F1 |
|---|---|---|---|
| **Ours: classifier on embeddings + neighbour vote** | **0.985** | **0.946** | **0.965** |
| Exact phrase signature filter | 0.949 | 0.973 | 0.961 |
| TF IDF + Naive Bayes (baseline) | 0.979 | 0.903 | 0.939 |
| Keyword + blocklist filter (baseline) | 0.986 | 0.828 | 0.900 |

**Robustness** (detection rate on 500 test phishing emails, before and after rewriting)

| System | Original | Rewritten |
|---|---|---|
| **Full system** | **0.948** | **0.932** |
| TF IDF + Naive Bayes | 0.894 | 0.862 |
| Keyword + blocklist filter | 0.814 | **0.000** |
| Exact phrase signature filter | 0.974 | 0.942 |

**Task 3, family matching** (share of top 5 from the correct family): ours 0.251, sender domain baseline 0.326. Read the caveat below before quoting this.

The notebook explains each result and lists what they do and do not support. The most important caveats:

* The sender domain baseline is partly built into the family labels (families come from shared sender domains, link domains and templates), so it has an unfair advantage on Task 3.
* The automatic rewriting changes about a third of each email's 5 word phrases, so exact phrase matching still works on it; a stronger paraphraser would make the robustness test harder.
* Legitimate mail is 20 years older than the phishing, which makes classification easier than in real life.

## Reproduce everything

```bash
# 1. Get the data (Phishing Pot and SpamAssassin from GitHub, Enron Spam CSV from GitHub)
git clone --depth 1 https://github.com/rf-peixoto/phishing_pot.git data/raw/phishing_pot
git clone --depth 1 --filter=blob:none --sparse https://github.com/stdlib-js/datasets-spam-assassin.git data/raw/sa
(cd data/raw/sa && git sparse-checkout set data/easy-ham-1 data/easy-ham-2 data/hard-ham-1)
git clone --depth 1 https://github.com/MWiechmann/enron_spam_data.git data/raw/enron && (cd data/raw/enron && unzip -o enron_spam_data.zip)

# 2. Convert the raw email folders to JSON Lines
python scripts/eml_to_jsonl.py data/raw/phishing_pot/email data/raw/phishing_pot.jsonl --label phish --source phishing_pot
for d in easy-ham-1 easy-ham-2 hard-ham-1; do python scripts/eml_to_jsonl.py data/raw/sa/data/$d data/raw/spamassassin.jsonl --label ham --source spamassassin; done

# 3. Clean, dedupe, balance, assign families, split by time
python scripts/prepare_data.py --source data/raw/phishing_pot.jsonl:phish data/raw/spamassassin.jsonl:ham data/raw/enron/enron_spam_data.csv:ham_only --max-per-source 8000

# 4. Embed (cached in data/emb_cache) and run every experiment into results/
python scripts/embed_cache.py data/processed/train.jsonl data/processed/val.jsonl data/processed/test.jsonl
for s in build classification retrieval family clustering robustness mutation latency; do python scripts/run_experiments.py $s; done
python scripts/run_experiments.py retrieval --methods tfidf minhash hybrid

# 5. Build the app index and open the notebook
python scripts/build_app_index.py
jupyter notebook notebooks/evaluation.ipynb
```

**Adding Nazario:** `python scripts/download_corpora.py nazario --years 2023 2024`, then add `data/raw/nazario/phishing-2024.mbox:phish` to the `--source` list in step 3 and rerun steps 3 to 5.

## Notes

* The embedding model files in `models/` are an ONNX export of sentence-transformers/all-MiniLM-L6-v2 taken from a GitHub mirror (the build machine could not reach Hugging Face). Their checksums match the mirror's SHA256SUMS, and paraphrases score high while unrelated text scores low. To use the official PyTorch model instead, `pip install sentence-transformers` and build with `--semantic sbert`.
* `python -m pytest -q` runs the smoke tests on the bundled synthetic sample in `data/sample/`.
