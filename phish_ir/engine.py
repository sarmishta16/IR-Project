"""SeenBeforeEngine: ties every retriever together and answers "have I seen this email before?"."""  # Module docstring

import pickle  # Save and load the built engine
import re  # Detect raw emails pasted with headers
import time  # Measure query latency
from pathlib import Path  # File paths

from .classify import EmbeddingKNNClassifier  # Task 2: phishing or legitimate
from .families import family_names  # Task 3: readable scam family names
from .fusion import reciprocal_rank_fusion, weighted_score_fusion  # Rank fusion strategies
from .indicators import IndicatorIndex  # URL and sender matching
from .lexical import InvertedIndex  # TF-IDF and BM25
from .minhash import MinHashLSH, jaccard, shingles  # Near duplicate detection
from .preprocess import Email, extract_urls, parse_raw_email, tokenize  # Records and text helpers
from .semantic import SemanticIndex  # Dense embeddings

METHODS = ("tfidf", "bm25", "minhash", "semantic", "indicators", "hybrid", "hybrid_weighted")  # Every ranking method we expose
HEADER_RE = re.compile(r"^(from|subject|to|date|received|return-path|message-id):", re.IGNORECASE | re.MULTILINE)  # Raw email headers

# Default fusion weights (re tune them on your real corpus with evaluation.tune_fusion_weights)
DEFAULT_WEIGHTS = {"tfidf": 1.0, "semantic": 0.5, "minhash": 0.5, "indicators": 0.3}  # Picked by the grid search in the notebook
MINHASH_FUSION_FLOOR = 0.15  # Minimum Jaccard for a MinHash hit to take part in fusion


class SeenBeforeEngine:  # The full retrieval system
    def __init__(self, semantic_backend: str = "auto", fusion_weights: dict = None):  # Configuration
        self.semantic_backend = semantic_backend  # "auto", "sbert" or "lsa"
        self.weights = fusion_weights or dict(DEFAULT_WEIGHTS)  # Hybrid weights
        self.emails = {}  # doc id -> Email
        self.lexical = None  # InvertedIndex
        self.lsh = None  # MinHashLSH
        self.semantic = None  # SemanticIndex
        self.indicators = None  # IndicatorIndex
        self.classifier = None  # EmbeddingKNNClassifier
        self.family_names = {}  # family id -> readable name

    # ---------------------------------------------------------------- building
    def build(self, emails, verbose: bool = True) -> "SeenBeforeEngine":  # Index a list of Email records
        t0 = time.time()  # Start timer
        self.emails = {e.doc_id: e for e in emails}  # Store by id (duplicate ids keep the last one)
        docs = [(e.doc_id, e.text) for e in self.emails.values()]  # (id, text) pairs for text indexes
        self.lexical = InvertedIndex().build(docs)  # Inverted index for TF-IDF and BM25
        self.lsh = MinHashLSH().build(docs)  # MinHash LSH for near duplicates
        self.semantic = SemanticIndex(backend=self.semantic_backend).build(docs)  # Dense vectors
        self.indicators = IndicatorIndex().build(self.emails.values())  # URL and sender postings
        labels = [self.emails[d].label for d in self.semantic.doc_ids]  # Labels aligned with the vector rows
        self.classifier = EmbeddingKNNClassifier().fit(self.semantic.vectors, labels)  # Task 2 model
        self.family_names = family_names(self.emails.values())  # Task 3 display names
        if verbose:  # Optional progress message
            print(f"Indexed {len(docs)} emails in {time.time() - t0:.1f}s "  # Document count and time
                  f"(vocab={len(self.lexical.postings)}, semantic={self.semantic.backend})")  # Vocabulary and backend
        return self  # Allow chaining

    def save(self, path) -> None:  # Persist the built engine
        Path(path).parent.mkdir(parents=True, exist_ok=True)  # Create the folder
        with open(path, "wb") as fh:  # Binary write
            pickle.dump(self, fh)  # Serialise everything

    @staticmethod  # Called on the class
    def load(path) -> "SeenBeforeEngine":  # Load a saved engine
        with open(path, "rb") as fh:  # Binary read
            return pickle.load(fh)  # Deserialise

    # ---------------------------------------------------------------- queries
    @staticmethod  # Does not need the instance
    def make_query(text: str = "", subject: str = "", sender: str = "") -> Email:  # Turn user input into an Email
        if HEADER_RE.search(text[:2000] or "") and not subject:  # Looks like a raw email with headers
            return parse_raw_email(text, doc_id="__query__", source="query")  # Parse headers and MIME
        return Email(doc_id="__query__", subject=subject, body=text, sender=sender,  # Plain pasted text
                     source="query", urls=extract_urls(f"{subject} {text}"))  # Pull links out of the text

    def rank(self, query: Email, method: str = "hybrid", k: int = 10, depth: int = 50, exclude=None) -> list:  # Ranked (doc_id, score)
        exclude = set(exclude or ())  # Docs to drop (used in evaluation so a doc cannot match itself)
        if method not in METHODS:  # Validate the method name
            raise ValueError(f"method must be one of {METHODS}")  # Helpful error
        if method in ("hybrid", "hybrid_weighted"):  # Fusion methods need every base run
            runs = {m: self._base_run(query, m, depth + len(exclude)) for m in self.weights}  # One run per weighted method
            if "minhash" in runs:  # Low Jaccard tails are noise; only real near duplicates should vote in the fusion
                runs["minhash"] = [(d, sc) for d, sc in runs["minhash"] if sc >= MINHASH_FUSION_FLOOR]  # Keep strong overlaps only
            fuse = reciprocal_rank_fusion if method == "hybrid" else weighted_score_fusion  # Pick the fusion function
            ranked = fuse(runs, weights=self.weights)  # Combine the runs
        else:  # Single method
            ranked = self._base_run(query, method, depth + len(exclude))  # One run
        return [(d, s) for d, s in ranked if d not in exclude][:k]  # Filter and cut to k

    def _base_run(self, query: Email, method: str, depth: int) -> list:  # Run one base retriever
        if method == "tfidf":  # Vector space model
            return self.lexical.search_tfidf(query.text, depth)  # Cosine over TF-IDF
        if method == "bm25":  # Probabilistic model
            return self.lexical.search_bm25(query.text, depth)  # Okapi BM25
        if method == "minhash":  # Near duplicate model
            return self.lsh.query(query.text, depth)  # Jaccard over shingles
        if method == "semantic":  # Dense model
            return self.semantic.search(query.text, depth)  # Cosine over embeddings
        if method == "indicators":  # IOC model
            return self.indicators.search(query, depth)  # Shared URLs and domains
        raise ValueError(method)  # Should never happen

    # ---------------------------------------------------------------- verdict
    def evidence(self, query: Email, doc_id: str) -> dict:  # Absolute similarity scores between query and one doc
        doc = self.emails[doc_id]  # The matched email
        qtok, dtok = set(tokenize(query.text)), set(tokenize(doc.text))  # Token sets
        placeholders = {"urltoken", "emailtoken", "num"}  # Normalisation placeholders are not useful to show
        shared_terms = sorted((qtok & dtok) - placeholders, key=lambda t: -self.lexical.idf(t))[:10]  # Rarest shared words explain the match best
        sem_score = self.semantic.similarity(query.text, doc_id)  # Cosine between query and this doc
        return {  # Bundle all evidence
            "jaccard": round(jaccard(shingles(query.text), shingles(doc.text)), 3),  # Near duplicate overlap
            "semantic": round(float(sem_score), 3),  # Meaning similarity
            "indicator": round(self.indicators.pair_score(query, doc_id), 3),  # Shared IOCs
            "shared_terms": shared_terms,  # Words to highlight
            "shared_indicators": self.indicators.shared(query, doc_id),  # IOCs to list
            "strong_ioc": self.indicators.strong_overlap(query, doc_id),  # True if a distinctive URL or link domain is reused
        }

    def verdict(self, ev: dict) -> tuple:  # Map evidence to a label and an explanation
        sem_thr = 0.75  # Cosine threshold for "same meaning" (tune it in the evaluation notebook)
        if ev["jaccard"] >= 0.6 or (ev["semantic"] >= 0.95 and ev["jaccard"] >= 0.3):  # Almost the same text
            return "SEEN BEFORE", "Near duplicate of a known email (same campaign, minor edits)."  # Strongest verdict
        if ev["jaccard"] >= 0.2 or ev["indicator"] >= 0.5 or ev["strong_ioc"]:  # Shared phrasing or shared infrastructure
            return "SIMILAR CAMPAIGN", "Shares phrasing or infrastructure (URLs, domains) with a known email."  # Medium verdict
        if ev["semantic"] >= sem_thr and ev["jaccard"] >= 0.04:  # Same meaning, plus at least a little shared wording
            return "SIMILAR CAMPAIGN", "Reworded variant: same meaning as a known email with different wording."  # Medium verdict
        return "NEW", "No close match in the index; treat as previously unseen."  # Nothing close

    def classify(self, query: Email, exclude_doc: str = None) -> dict:  # Task 2: phishing or legitimate with confidence
        qvec = self.semantic.encode_query(query.text)  # Query embedding
        excl = self.semantic.doc_ids.index(exclude_doc) if exclude_doc else None  # Leave one out support
        p = self.classifier.predict_proba(qvec, self.semantic.vectors, exclude=excl)  # Probabilities
        t = getattr(self, "threshold", 0.5)  # Decision threshold chosen on the validation split
        label = "phishing" if p["p_phish"] >= t else "legitimate"  # Decision
        p_cal = 0.5 + 0.5 * (p["p_phish"] - t) / (1 - t) if p["p_phish"] >= t else 0.5 * p["p_phish"] / t  # Rescale so the threshold maps to 0.5
        conf = p_cal if label == "phishing" else 1 - p_cal  # Confidence in the chosen label
        return {"label": label, "confidence": round(conf, 4), **{k: round(v, 4) for k, v in p.items()}}  # Result

    def predict_family(self, query: Email, k: int = 5, exclude=None) -> dict:  # Task 3: which scam family
        hits = [(d, s) for d, s in self.semantic.search(query.text, k + len(exclude or ())) if d not in set(exclude or ())][:k]  # Top k neighbours
        votes = {}  # family -> summed similarity
        for d, s in hits:  # Each neighbour
            e = self.emails[d]  # Its email
            if e.label == "phish" and e.campaign_id:  # Only phishing neighbours carry a family
                votes[e.campaign_id] = votes.get(e.campaign_id, 0.0) + max(s, 0.0)  # Similarity weighted vote
        if not votes:  # No phishing neighbours
            return {"family": None, "name": None, "share": 0.0}  # No family
        fam = max(votes, key=votes.get)  # Winning family
        share = sum(1 for d, _ in hits if self.emails[d].campaign_id == fam) / max(len(hits), 1)  # Share of top k from it
        return {"family": fam, "name": self.family_names.get(fam, ""), "share": round(share, 2),  # Family, readable name, support
                "family_size": sum(1 for e in self.emails.values() if e.campaign_id == fam)}  # Known members

    def check(self, text: str = "", subject: str = "", sender: str = "", method: str = "semantic", k: int = 5) -> dict:  # Main public API (semantic ranking is the proposal method)
        t0 = time.time()  # Latency timer
        query = self.make_query(text, subject, sender)  # Build the query email
        ranked = self.rank(query, method=method, k=k)  # Ranked candidates
        results = []  # Output rows
        for rank, (doc_id, score) in enumerate(ranked, start=1):  # Each candidate with its rank
            doc = self.emails[doc_id]  # The matched email
            ev = self.evidence(query, doc_id)  # Absolute evidence
            label, _ = self.verdict(ev)  # Per result match strength
            results.append({"rank": rank, "score": round(float(score), 4), "match": label,  # Ranking info
                            "similarity_pct": round(max(ev["semantic"], 0.0) * 100, 1),  # "92% similar" as in the proposal
                            "family_name": self.family_names.get(doc.campaign_id, ""),  # Readable family
                            "evidence": ev, **doc.to_dict()})  # Evidence and the stored email
        top_label, reason = self.verdict(results[0]["evidence"]) if results else ("NEW", "Index returned no candidates.")  # Overall verdict from the best hit
        known_phish = bool(results) and results[0]["label"] == "phish" and top_label != "NEW"  # Is the closest match a known phish
        cls = self.classify(query)  # Task 2 answer
        fam = self.predict_family(query) if cls["label"] == "phishing" else {"family": None, "name": None, "share": 0.0}  # Task 3 answer
        return {  # Final response
            "classification": cls,  # Is it phishing, with confidence
            "family": fam,  # Which campaign
            "verdict": top_label,  # SEEN BEFORE, SIMILAR CAMPAIGN or NEW
            "reason": reason,  # Short explanation
            "closest_is_known_phish": known_phish,  # Threat hint for analysts
            "method": method,  # Ranking method used
            "query": {"subject": query.subject, "sender": query.sender, "urls": query.urls},  # What we parsed
            "results": results,  # Ranked matches
            "latency_ms": round((time.time() - t0) * 1000, 1),  # Time taken
        }

    def stats(self) -> dict:  # Index statistics for the UI
        labels = {}  # Count per label
        for e in self.emails.values():  # Every email
            labels[e.label] = labels.get(e.label, 0) + 1  # Increment
        return {"documents": len(self.emails), "vocabulary": len(self.lexical.postings),  # Size info
                "labels": labels, "semantic_backend": self.semantic.backend,  # Composition and backend
                "sources": sorted({e.source for e in self.emails.values()})}  # Corpora included
