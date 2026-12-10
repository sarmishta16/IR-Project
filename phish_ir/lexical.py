"""Inverted index with TF-IDF cosine and Okapi BM25 ranking, implemented from scratch."""  # Module docstring

import math  # log and sqrt for the scoring formulas
from collections import Counter, defaultdict  # Term counting and postings lists

from .preprocess import tokenize  # Shared tokenizer so queries and documents match


class InvertedIndex:  # Classic term to postings index
    def __init__(self, k1: float = 1.5, b: float = 0.75):  # BM25 hyper parameters
        self.k1 = k1  # Term frequency saturation; higher means repeated words keep adding score
        self.b = b  # Length normalisation strength; 1 means full normalisation
        self.postings = defaultdict(dict)  # term -> {doc_index: term_frequency}
        self.doc_len = []  # Number of tokens in each document
        self.doc_ids = []  # External id for each internal doc index
        self.doc_norm = []  # Euclidean norm of each TF-IDF document vector (for cosine)
        self.avgdl = 0.0  # Average document length (BM25 needs it)
        self.N = 0  # Number of indexed documents

    def build(self, docs) -> "InvertedIndex":  # docs is a list of (doc_id, text) pairs
        for idx, (doc_id, text) in enumerate(docs):  # Walk documents with an internal index
            tf = Counter(tokenize(text))  # Term frequencies for this document
            self.doc_ids.append(doc_id)  # Remember the external id
            self.doc_len.append(sum(tf.values()))  # Store the token count
            for term, freq in tf.items():  # Every distinct term
                self.postings[term][idx] = freq  # Add a posting
        self.N = len(self.doc_ids)  # Total documents
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0  # Mean length, guarding empty corpora
        self._compute_norms()  # Precompute TF-IDF vector norms
        return self  # Allow chaining

    def idf(self, term: str) -> float:  # BM25 style IDF with +1 so it is never negative
        n = len(self.postings.get(term, {}))  # Document frequency of the term
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))  # Robertson Sparck Jones IDF

    def _tfidf_weight(self, tf: int, term: str) -> float:  # Log scaled TF times IDF
        return (1 + math.log(tf)) * self.idf(term) if tf > 0 else 0.0  # Zero for absent terms

    def _compute_norms(self) -> None:  # Document vector lengths for cosine similarity
        sq = [0.0] * self.N  # Running sum of squared weights per document
        for term, plist in self.postings.items():  # Every term
            for idx, tf in plist.items():  # Every document containing it
                sq[idx] += self._tfidf_weight(tf, term) ** 2  # Accumulate the squared weight
        self.doc_norm = [math.sqrt(s) or 1.0 for s in sq]  # Square root, avoiding division by zero

    def search_tfidf(self, query: str, k: int = 10) -> list:  # Cosine similarity in TF-IDF space
        qtf = Counter(tokenize(query))  # Query term frequencies
        qw = {t: self._tfidf_weight(f, t) for t, f in qtf.items() if t in self.postings}  # Query weights for known terms
        qnorm = math.sqrt(sum(w * w for w in qw.values())) or 1.0  # Query vector length
        scores = defaultdict(float)  # Accumulator per document (term at a time evaluation)
        for term, w in qw.items():  # Each query term
            for idx, tf in self.postings[term].items():  # Each matching document
                scores[idx] += w * self._tfidf_weight(tf, term)  # Dot product contribution
        ranked = [(self.doc_ids[i], s / (qnorm * self.doc_norm[i])) for i, s in scores.items()]  # Normalise to cosine
        return sorted(ranked, key=lambda x: -x[1])[:k]  # Highest scores first

    def search_bm25(self, query: str, k: int = 10) -> list:  # Okapi BM25 ranking
        qterms = set(tokenize(query))  # Unique query terms (long email queries repeat words a lot)
        scores = defaultdict(float)  # Accumulator per document
        for term in qterms:  # Each query term
            plist = self.postings.get(term)  # Its postings list
            if not plist:  # Unknown term contributes nothing
                continue  # Next term
            idf = self.idf(term)  # Inverse document frequency
            for idx, tf in plist.items():  # Every document containing the term
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)  # Length normalised k1
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)  # BM25 term score
        ranked = [(self.doc_ids[i], s) for i, s in scores.items()]  # Attach external ids
        return sorted(ranked, key=lambda x: -x[1])[:k]  # Top k

    def bm25_self_score(self, query: str) -> float:  # Score a query would get against an identical document
        tf = Counter(tokenize(query))  # Query treated as a document
        dl = sum(tf.values()) or 1  # Its length
        total = 0.0  # Running score
        for term, f in tf.items():  # Each distinct term
            if term not in self.postings:  # Unknown terms never score
                continue  # Skip
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)  # Length normalised k1
            total += self.idf(term) * f * (self.k1 + 1) / (f + norm)  # BM25 term score
        return total or 1.0  # Used to turn raw BM25 into a rough 0 to 1 similarity
