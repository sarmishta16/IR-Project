"""IR evaluation: ranking metrics and three experiment designs used in the notebook."""  # Module docstring

import math  # log2 for nDCG
import random  # Sampling queries
from collections import defaultdict  # Grouping by campaign

from .mutate import mutate  # Variant generator for synthetic queries


# ------------------------------------------------------------------ metrics
def precision_at_k(ranked, relevant, k):  # Fraction of the top k that is relevant
    return sum(1 for d in ranked[:k] if d in relevant) / k  # Hits divided by k


def recall_at_k(ranked, relevant, k):  # Fraction of relevant docs found in the top k
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant) if relevant else 0.0  # Hits over total relevant


def average_precision(ranked, relevant):  # Mean of precision at each relevant hit
    hits, total = 0, 0.0  # Running hit count and precision sum
    for i, d in enumerate(ranked, start=1):  # Walk the ranking
        if d in relevant:  # A relevant doc
            hits += 1  # One more hit
            total += hits / i  # Precision at this rank
    return total / len(relevant) if relevant else 0.0  # Divide by all relevant docs (missed ones count as zero)


def reciprocal_rank(ranked, relevant):  # 1 / rank of the first relevant doc
    for i, d in enumerate(ranked, start=1):  # Walk the ranking
        if d in relevant:  # First relevant doc
            return 1.0 / i  # Its reciprocal rank
    return 0.0  # None found


def ndcg_at_k(ranked, relevant, k):  # Normalised discounted cumulative gain with binary relevance
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)  # Gain discounted by rank
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))  # Best possible DCG
    return dcg / ideal if ideal else 0.0  # Normalise


def evaluate_run(results: dict, qrels: dict, k: int = 10) -> dict:  # Average every metric over queries
    rows = defaultdict(list)  # metric -> per query values
    for qid, ranked in results.items():  # Each query
        rel = qrels.get(qid, set())  # Its relevant docs
        if not rel:  # Queries without judgments are skipped
            continue  # Next query
        rows["P@1"].append(precision_at_k(ranked, rel, 1))  # Is the top hit right
        rows["P@5"].append(precision_at_k(ranked, rel, 5))  # Precision in the top 5
        rows[f"R@{k}"].append(recall_at_k(ranked, rel, k))  # Recall in the top k
        rows["MAP"].append(average_precision(ranked, rel))  # Average precision
        rows["MRR"].append(reciprocal_rank(ranked, rel))  # Reciprocal rank
        rows[f"nDCG@{k}"].append(ndcg_at_k(ranked, rel, k))  # nDCG
    return {m: round(sum(v) / len(v), 4) for m, v in rows.items()}  # Means rounded for tables


def roc_auc(pos_scores, neg_scores):  # Area under the ROC curve via the Mann Whitney statistic
    if not pos_scores or not neg_scores:  # Need both classes
        return float("nan")  # Undefined
    wins = 0.0  # Count of correctly ordered pairs
    for p in pos_scores:  # Each positive
        for n in neg_scores:  # Each negative
            wins += 1.0 if p > n else 0.5 if p == n else 0.0  # Ties count half
    return wins / (len(pos_scores) * len(neg_scores))  # Fraction of correctly ordered pairs


# ------------------------------------------------------------------ experiments
BASE_METHODS = ["tfidf", "bm25", "minhash", "semantic", "indicators", "hybrid", "hybrid_weighted"]  # Methods compared


def campaign_retrieval(engine, methods=BASE_METHODS, k: int = 10, label: str = "phish") -> dict:  # Experiment 1
    """Leave one out: every phish email queries the index; relevant = other emails of the same campaign."""  # Docstring
    by_campaign = defaultdict(set)  # campaign id -> doc ids
    for e in engine.emails.values():  # Every indexed email
        if e.campaign_id and e.label == label:  # Only labelled campaigns
            by_campaign[e.campaign_id].add(e.doc_id)  # Group by campaign
    queries = [e for e in engine.emails.values() if e.campaign_id in by_campaign and len(by_campaign[e.campaign_id]) > 1]  # Need at least one sibling
    qrels = {q.doc_id: by_campaign[q.campaign_id] - {q.doc_id} for q in queries}  # Siblings are relevant
    table = {}  # method -> metrics
    for m in methods:  # Each method
        results = {q.doc_id: [d for d, _ in engine.rank(q, method=m, k=k, exclude={q.doc_id})] for q in queries}  # Run all queries
        table[m] = evaluate_run(results, qrels, k)  # Score the run
    return table  # Metrics table


def variant_retrieval(engine, n_queries: int = 100, strengths=("light", "medium", "heavy"),
                      methods=BASE_METHODS, k: int = 10, seed: int = 0, label: str = "phish") -> dict:  # Experiment 2
    """Works on ANY corpus (no campaign labels needed): mutate an indexed email; the original must be retrieved."""  # Docstring
    rng = random.Random(seed)  # Reproducible sampling
    pool = [e for e in engine.emails.values() if e.label == label and len(e.text) > 80] or list(engine.emails.values())  # Candidate sources
    sources = rng.sample(pool, min(n_queries, len(pool)))  # Sampled source emails
    out = {}  # (strength, method) -> metrics
    for s in strengths:  # Each mutation strength
        queries = [mutate(src, strength=s, seed=rng.randint(0, 10 ** 6), new_id=f"q_{src.doc_id}") for src in sources]  # Make variants
        qrels = {}  # Relevant set per query
        for q, src in zip(queries, sources):  # Pair each variant with its source
            rel = {src.doc_id}  # The source itself is always relevant
            if src.campaign_id:  # If the corpus has campaign labels, siblings are relevant too
                rel |= {d for d, e in engine.emails.items() if e.campaign_id == src.campaign_id}  # Same campaign
            qrels[q.doc_id] = rel  # Store
        for m in methods:  # Each method
            results = {q.doc_id: [d for d, _ in engine.rank(q, method=m, k=k)] for q in queries}  # Run queries
            out[(s, m)] = evaluate_run(results, qrels, k)  # Score
    return out  # Nested metrics


def seen_unseen_detection(build_engine, emails, holdout_frac: float = 0.3, seed: int = 0,
                          methods=("tfidf", "bm25", "minhash", "semantic", "hybrid")) -> dict:  # Experiment 3
    """Hold out whole campaigns. Variants of indexed campaigns should be flagged; held out campaigns should look NEW."""  # Docstring
    rng = random.Random(seed)  # Reproducible split
    campaigns = sorted({e.campaign_id for e in emails if e.label == "phish" and e.campaign_id})  # Phish campaign ids
    held = set(rng.sample(campaigns, max(1, int(len(campaigns) * holdout_frac))))  # Campaigns never indexed
    indexed = [e for e in emails if e.campaign_id not in held]  # Training side
    engine = build_engine(indexed)  # Fresh engine without the held out campaigns
    pos = [mutate(e, "medium", seed=rng.randint(0, 10 ** 6), new_id=f"pos_{e.doc_id}")  # Variants of seen campaigns
           for e in indexed if e.label == "phish"]  # Only phish
    neg = [e for e in emails if e.campaign_id in held]  # Emails from unseen campaigns
    report = {"held_out_campaigns": sorted(held), "n_pos": len(pos), "n_neg": len(neg), "auc": {}, "verdicts": {}}  # Output skeleton
    for m in methods:  # Each method
        top = lambda q: (engine.rank(q, method=m, k=1) or [(None, 0.0)])[0]  # noqa: E731  Best hit and score
        if m == "hybrid":  # RRF scores are rank based, so use the evidence of the top hit instead
            def score(q):  # Absolute similarity of the top hybrid hit
                d, _ = top(q)  # Top doc
                if d is None:  # Nothing retrieved
                    return 0.0  # Lowest score
                ev = engine.evidence(q, d)  # Evidence
                return max(ev["jaccard"] * 1.5, ev["semantic"], ev["indicator"])  # Strongest signal
        else:  # Single methods: raw top score
            def score(q):  # Top score
                return top(q)[1]  # Score of the best hit
        report["auc"][m] = round(roc_auc([score(q) for q in pos], [score(q) for q in neg]), 4)  # AUC for this method
    pred = lambda q: engine.check(q.body, subject=q.subject, sender=q.sender, k=1)["verdict"] != "NEW"  # noqa: E731  Verdict says seen
    tp = sum(pred(q) for q in pos)  # Seen variants flagged
    fp = sum(pred(q) for q in neg)  # Unseen campaigns wrongly flagged
    fn, tn = len(pos) - tp, len(neg) - fp  # Remaining cells of the confusion matrix
    prec = tp / (tp + fp) if tp + fp else 0.0  # Precision of the verdict
    rec = tp / (tp + fn) if tp + fn else 0.0  # Recall of the verdict
    report["verdicts"] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": round(prec, 4), "recall": round(rec, 4),  # Confusion matrix
                          "F1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,  # F1
                          "accuracy": round((tp + tn) / (len(pos) + len(neg)), 4)}  # Accuracy
    return report  # Full report


def tune_fusion_weights(engine, grid=None, n_variant_queries: int = 40, seed: int = 0) -> list:  # Grid search for hybrid weights
    """Score every weight combination by the mean of campaign MAP and heavy variant MAP. Use a dev split of real data."""  # Docstring
    import itertools  # Cartesian product of the grid
    grid = grid or {"tfidf": [0, 1.0], "bm25": [0, 0.5], "minhash": [0, 0.5, 1.0], "semantic": [0, 0.5, 1.0], "indicators": [0, 0.3]}  # Default grid
    original = dict(engine.weights)  # Remember the current weights
    has_campaigns = any(e.campaign_id for e in engine.emails.values())  # Campaign labels may be missing on real corpora
    rows = []  # Results
    names = list(grid)  # Method names in a fixed order
    for combo in itertools.product(*(grid[n] for n in names)):  # Every combination
        w = {n: v for n, v in zip(names, combo) if v > 0}  # Drop zero weights
        if not w:  # Skip the empty combination
            continue  # Next combination
        engine.weights = w  # Apply the weights
        camp = campaign_retrieval(engine, methods=["hybrid"])["hybrid"]["MAP"] if has_campaigns else float("nan")  # Experiment 1 score
        var = variant_retrieval(engine, n_queries=n_variant_queries, strengths=("heavy",), methods=["hybrid"], seed=seed)[("heavy", "hybrid")]["MAP"]  # Experiment 2 score
        score = var if not has_campaigns else (camp + var) / 2  # Combined objective
        rows.append({"weights": w, "campaign_MAP": camp, "heavy_variant_MAP": var, "objective": round(score, 4)})  # Record
    engine.weights = original  # Restore the original weights
    return sorted(rows, key=lambda r: -r["objective"])  # Best first


# ================================================================== proposal experiments (train index, held out test set)
def _sample(items, n, seed):  # Reproducible subsample
    items = list(items)  # Materialise
    return random.Random(seed).sample(items, n) if n and len(items) > n else items  # Sample only when too many


def retrieval_eval(engine, test, methods=("semantic", "bm25", "tfidf", "minhash", "hybrid"), k: int = 5,
                   n_queries: int = 500, seed: int = 0) -> dict:  # Proposal Task 1
    """Queries: held out phishing emails whose family exists in the index. Relevant: indexed emails of that family."""  # Docstring
    fam_docs = defaultdict(set)  # family -> indexed doc ids
    for d, e in engine.emails.items():  # Each indexed email
        if e.label == "phish" and e.campaign_id:  # Phishing with a family
            fam_docs[e.campaign_id].add(d)  # Group
    queries = _sample([q for q in test if q.label == "phish" and q.campaign_id in fam_docs], n_queries, seed)  # Answerable queries
    qrels = {q.doc_id: fam_docs[q.campaign_id] for q in queries}  # Relevance judgments
    table = {}  # method -> metrics
    for m in methods:  # Each method
        res = {q.doc_id: [d for d, _ in engine.rank(q, method=m, k=max(k, 10))] for q in queries}  # Ranked lists
        table[m] = evaluate_run(res, qrels, k=10)  # P@1, P@5, MAP, MRR, nDCG@10
    return {"n_queries": len(queries), "table": table}  # Results


def _binary_metrics(y_true, y_pred, scores=None) -> dict:  # Accuracy, precision, recall, F1 (and AUC when scores are given)
    from sklearn import metrics  # Standard implementations
    out = {"accuracy": metrics.accuracy_score(y_true, y_pred), "precision": metrics.precision_score(y_true, y_pred, zero_division=0),
           "recall": metrics.recall_score(y_true, y_pred, zero_division=0), "F1": metrics.f1_score(y_true, y_pred, zero_division=0)}  # Core metrics
    if scores is not None and len(set(y_true)) > 1:  # AUC needs both classes and a score
        out["ROC_AUC"] = metrics.roc_auc_score(y_true, scores)  # Ranking quality of the score
    return {k: round(float(v), 4) for k, v in out.items()}  # Rounded


def best_threshold(y, scores) -> float:  # Decision threshold that maximises F1 (chosen on the validation split)
    from sklearn.metrics import f1_score  # F1
    grid = [i / 100 for i in range(5, 100)]  # Candidate thresholds 0.05 to 0.99
    return max(grid, key=lambda t: f1_score(y, [int(s >= t) for s in scores], zero_division=0))  # Best one


def classification_eval(engine, train, test, val=None, nb=None, kw=None) -> dict:  # Proposal Task 2
    """Our method (logistic regression on embeddings + kNN vote) vs TF IDF + Naive Bayes vs keyword/blocklist filter.
    Decision thresholds for the probabilistic systems are tuned on the validation split, never on test."""  # Docstring
    from .classify import KeywordBlocklistFilter, TfidfNaiveBayes  # Baselines
    nb = nb or TfidfNaiveBayes().fit([e.text for e in train], [e.label for e in train])  # Baseline 1
    kw = kw or KeywordBlocklistFilter().fit(train)  # Baseline 2
    th = {"ours": 0.5, "lr": 0.5, "knn": 0.5, "nb": 0.5}  # Default thresholds
    if val:  # Tune on validation
        yv = [1 if e.label == "phish" else 0 for e in val]  # Validation labels
        pv = [engine.classify(e) for e in val]  # Our validation probabilities
        th = {"ours": best_threshold(yv, [p["p_phish"] for p in pv]), "lr": best_threshold(yv, [p["p_lr"] for p in pv]),  # Ours
              "knn": best_threshold(yv, [p["p_knn"] for p in pv]),  # Vote only
              "nb": best_threshold(yv, list(nb.predict_proba([e.text for e in val])))}  # Naive Bayes
    y = [1 if e.label == "phish" else 0 for e in test]  # Ground truth
    probs = [engine.classify(e) for e in test]  # Our probabilities
    p_all = [p["p_phish"] for p in probs]  # Combined
    p_nb = list(nb.predict_proba([e.text for e in test]))  # Naive Bayes probabilities
    kw_pred = [int(kw.predict(e)) for e in test]  # Phrase signature filter decisions
    kw.use_phrases = False  # Switch to the classic keyword + blocklist filter
    kw_simple = [int(kw.predict(e)) for e in test]  # Its decisions
    kw.use_phrases = True  # Restore
    table = {  # One row per system
        "ours: LR + kNN vote": _binary_metrics(y, [int(p >= th["ours"]) for p in p_all], p_all),  # Full method
        "ours: LR on embeddings only": _binary_metrics(y, [int(p["p_lr"] >= th["lr"]) for p in probs], [p["p_lr"] for p in probs]),  # Ablation
        "ours: kNN vote only": _binary_metrics(y, [int(p["p_knn"] >= th["knn"]) for p in probs], [p["p_knn"] for p in probs]),  # Ablation
        "baseline: TF-IDF + Naive Bayes": _binary_metrics(y, [int(p >= th["nb"]) for p in p_nb], p_nb),  # Proposal baseline
        "baseline: keyword + blocklist filter": _binary_metrics(y, kw_simple),  # Classic filter from the proposal
        "baseline: exact phrase signature filter": _binary_metrics(y, kw_pred),  # Stronger exact match filter (learned 5 word phrases)
    }
    for row, key in (("ours: LR + kNN vote", "ours"), ("ours: LR on embeddings only", "lr"), ("ours: kNN vote only", "knn"),  # Record thresholds
                     ("baseline: TF-IDF + Naive Bayes", "nb")):  # in the table
        table[row]["threshold (from val)"] = th[key]  # For transparency
    preds = [{"doc_id": e.doc_id, "label": e.label, "source": e.source, "subject": e.subject, "p_ours": round(p, 3),  # Per email rows
              "p_nb": round(float(q), 3), "keyword": k} for e, p, q, k in zip(test, p_all, p_nb, kw_pred)]  # for error analysis
    return {"table": table, "predictions": preds, "nb": nb, "kw": kw, "thresholds": th}  # Everything the notebook needs


def family_eval(engine, test, k: int = 5, n_queries: int = 500, seed: int = 0) -> dict:  # Proposal Task 3 metric
    """Share of top 5 matches from the correct family: embedding neighbours vs grouping by sender domain only."""  # Docstring
    known = {e.campaign_id for e in engine.emails.values() if e.label == "phish"}  # Families in the index
    by_sender = defaultdict(list)  # sender domain -> indexed phishing emails, newest first
    for e in sorted(engine.emails.values(), key=lambda e: e.date, reverse=True):  # Newest first
        if e.label == "phish" and e.sender_domain:  # Phishing with a sender
            by_sender[e.sender_domain].append(e)  # Group
    queries = _sample([q for q in test if q.label == "phish" and q.campaign_id in known], n_queries, seed)  # Answerable queries
    ours, base, fam_acc = [], [], []  # Per query scores
    for q in queries:  # Each query
        top = [d for d, _ in engine.semantic.search(q.text, k)]  # Embedding neighbours
        ours.append(sum(engine.emails[d].campaign_id == q.campaign_id for d in top) / k)  # Share from the right family
        grp = by_sender.get(q.sender_domain, [])[:k]  # Sender domain baseline
        base.append(sum(e.campaign_id == q.campaign_id for e in grp) / k)  # Empty group scores 0
        fam_acc.append(engine.predict_family(q, k)["family"] == q.campaign_id)  # Does the predicted family match
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else float("nan")  # noqa: E731  Safe mean
    return {"n_queries": len(queries), "ours: embedding top 5": mean(ours), "baseline: same sender domain": mean(base),  # Proposal metric
            "predicted family accuracy (ours)": mean(fam_acc)}  # Extra: top 1 family decision


def clustering_check(engine, min_size: int = 2, seed: int = 42) -> dict:  # Proposal component 6: check the family labels
    from .families import cluster_embeddings, compare_clusterings  # Clustering helpers
    import numpy as np  # Vector maths
    pos = {d: i for i, d in enumerate(engine.semantic.doc_ids)}  # id -> vector row
    sizes = defaultdict(int)  # family sizes in the index
    for e in engine.emails.values():  # Each email
        if e.label == "phish":  # Only phishing
            sizes[e.campaign_id] += 1  # Count
    docs = [e for e in engine.emails.values() if e.label == "phish" and sizes[e.campaign_id] >= min_size]  # Non singleton families
    if len(docs) < 3:  # Too few to cluster
        return {"note": "not enough multi member families"}  # Nothing to report
    vecs = engine.semantic.vectors[[pos[e.doc_id] for e in docs]]  # Their vectors
    n_fam = len({e.campaign_id for e in docs})  # Number of heuristic families
    clusters = cluster_embeddings(np.asarray(vecs), n_fam, seed)  # k means with the same number of clusters
    out = compare_clusterings([e.campaign_id for e in docs], clusters)  # Agreement scores
    out.update({"emails": len(docs), "families": n_fam})  # Context
    return out  # Report


def robustness_eval(engine, test, nb, kw, n_queries: int = 500, seed: int = 0, nb_threshold: float = 0.5) -> dict:  # Proposal robustness test
    """Swap the brand, reword, replace sender and link. Detection rate on originals vs variants for every system."""  # Docstring
    rng = random.Random(seed)  # Reproducible variants
    phish = _sample([e for e in test if e.label == "phish"], n_queries, seed)  # Held out phishing emails
    variants = [mutate(e, "heavy", seed=rng.randint(0, 10 ** 6), new_id=f"rob_{e.doc_id}", swap_brand=True) for e in phish]  # Variants
    rows = {}  # setting -> detection rates
    for name, batch in (("original test phishing", phish), ("reworded + brand swap + new sender/link", variants)):  # Two settings
        ours = [engine.classify(e)["label"] == "phishing" for e in batch]  # Our decisions
        nbp = [p >= nb_threshold for p in nb.predict_proba([e.text for e in batch])]  # Naive Bayes decisions
        kwp = [kw.predict(e) for e in batch]  # Phrase signature filter decisions
        kw.use_phrases = False  # Classic keyword + blocklist filter
        kws = [kw.predict(e) for e in batch]  # Its decisions
        kw.use_phrases = True  # Restore
        known = {x.campaign_id for x in engine.emails.values()}  # Families in the index
        fam_ok = [engine.predict_family(v)["family"] == v.campaign_id for v in batch if v.campaign_id in known]  # Family still found
        rows[name] = {"full system": sum(ours) / len(batch), "TF-IDF + NB": sum(nbp) / len(batch),  # Detection rates
                      "keyword + blocklist filter": sum(kws) / len(batch),  # Proposal baseline
                      "exact phrase signature filter": sum(kwp) / len(batch),  # Stronger exact match baseline
                      "family still matched": (sum(fam_ok) / len(fam_ok)) if fam_ok else float("nan")}  # Retrieval side
    from .minhash import jaccard, shingles  # How much of the text actually changed
    overlap = [jaccard(shingles(p.text, 5), shingles(v.text, 5)) for p, v in zip(phish, variants)]  # 5 word phrase overlap
    return {"n": len(phish), "mean_5gram_overlap_original_vs_variant": round(sum(overlap) / len(overlap), 4),  # Rewrite depth
            "table": {k: {m: round(v, 4) for m, v in r.items()} for k, r in rows.items()},  # Rounded table
            "examples": [(p.subject, v.subject) for p, v in zip(phish[:5], variants[:5])]}  # A few before and after pairs
