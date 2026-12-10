"""Task 2: phishing vs legitimate classification, plus the two baselines from the proposal."""  # Module docstring

import re  # Phrase matching for the keyword filter

import numpy as np  # Vector maths

from .indicators import COMMON_DOMAINS  # Domains a blocklist must ignore
from .minhash import shingles  # Hashed word n grams for exact phrase signatures


class EmbeddingKNNClassifier:  # Our method: logistic regression on embeddings combined with a nearest neighbour vote
    def __init__(self, k: int = 10, alpha: float = 0.5):  # Configuration
        self.k = k  # Neighbours that vote
        self.alpha = alpha  # Weight of the logistic regression (1 - alpha goes to the vote)
        self.lr = None  # Fitted scikit learn model

    def fit(self, vectors: np.ndarray, labels) -> "EmbeddingKNNClassifier":  # Train on document vectors
        from sklearn.linear_model import LogisticRegression  # Linear classifier
        y = np.array([1 if l == "phish" else 0 for l in labels])  # 1 = phishing, 0 = legitimate
        self.labels = y  # Keep the training labels for the vote
        if len(set(y)) < 2:  # Only one class present (tiny corpora)
            self.lr = None  # Cannot fit a classifier
            return self  # The vote alone will be used
        self.lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0).fit(vectors, y)  # Fit with balanced classes
        return self  # Allow chaining

    def knn_vote(self, sims: np.ndarray, exclude: int = None) -> float:  # Similarity weighted share of phishing neighbours
        sims = sims.copy()  # Do not modify the caller's array
        if exclude is not None:  # Leave one out during evaluation on the training set
            sims[exclude] = -np.inf  # Never vote for itself
        top = np.argpartition(-sims, min(self.k, len(sims) - 1))[: self.k]  # Indices of the k most similar documents
        w = np.clip(sims[top], 0, None) + 1e-6  # Non negative weights
        return float(np.sum(w * self.labels[top]) / np.sum(w))  # Weighted phishing share

    def predict_proba(self, qvec: np.ndarray, doc_vectors: np.ndarray, exclude: int = None) -> dict:  # Probability of phishing
        sims = doc_vectors @ qvec  # Cosine to every training document (vectors are unit length)
        p_knn = self.knn_vote(sims, exclude)  # Neighbour vote
        p_lr = float(self.lr.predict_proba(qvec[None, :])[0, 1]) if self.lr is not None else p_knn  # Classifier probability
        p = self.alpha * p_lr + (1 - self.alpha) * p_knn  # Combined probability
        return {"p_phish": p, "p_lr": p_lr, "p_knn": p_knn}  # All three for analysis


class TfidfNaiveBayes:  # Baseline from the proposal: TF IDF features with multinomial Naive Bayes
    def fit(self, texts, labels) -> "TfidfNaiveBayes":  # Train
        from sklearn.feature_extraction.text import TfidfVectorizer  # Sparse features
        from sklearn.naive_bayes import MultinomialNB  # Classic spam filter model
        from .preprocess import normalize_text  # Same normalisation as the engine
        self.norm = normalize_text  # Remember the normaliser
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=100000, stop_words="english")  # Vocabulary
        X = self.vec.fit_transform([normalize_text(t) for t in texts])  # Fit and transform
        self.nb = MultinomialNB(alpha=0.1).fit(X, [1 if l == "phish" else 0 for l in labels])  # Fit the model
        return self  # Allow chaining

    def predict_proba(self, texts) -> np.ndarray:  # Probability of phishing for each text
        return self.nb.predict_proba(self.vec.transform([self.norm(t) for t in texts]))[:, 1]  # Positive class column


GENERIC_KEYWORDS = [  # Classic spam filter phrases (used by the keyword filter baseline)
    "verify your account", "account suspended", "account has been suspended", "confirm your identity", "click here",
    "update your payment", "unusual activity", "your password", "login to your account", "act now", "urgent action",
    "you have won", "claim your prize", "wire transfer", "gift card", "limited time", "dear customer", "security alert",
]


class KeywordBlocklistFilter:  # Baseline from the proposal: what an exact match filter does
    """Flags an email if it uses a known bad sender or link domain, repeats known phishing phrases word for word,
    or contains enough classic spam keywords."""  # Docstring

    def __init__(self, phrase_hits: int = 3, keyword_hits: int = 2, n: int = 5, use_phrases: bool = True):  # Thresholds
        self.use_phrases = use_phrases  # False = classic keyword + blocklist filter; True = also learned exact phrase signatures
        self.phrase_hits = phrase_hits  # Shared exact 5 word phrases needed to flag
        self.keyword_hits = keyword_hits  # Generic keywords needed to flag
        self.n = n  # Phrase length in words

    def fit(self, emails) -> "KeywordBlocklistFilter":  # Learn the blocklist and phrase signatures from training data
        phish = [e for e in emails if e.label == "phish"]  # Known phishing
        ham = [e for e in emails if e.label != "phish"]  # Known legitimate
        ham_domains = {d for e in ham for d in e.url_domains | ({e.sender_domain} if e.sender_domain else set())}  # Domains seen in good mail
        self.blocklist = {d for e in phish for d in e.url_domains | ({e.sender_domain} if e.sender_domain else set())}  # Bad domains
        self.blocklist -= ham_domains | COMMON_DOMAINS  # Never block domains that legitimate mail uses
        ham_phrases = set().union(*(shingles(e.text, self.n) for e in ham)) if ham else set()  # Phrases in good mail
        self.signatures = set().union(*(shingles(e.text, self.n) for e in phish)) - ham_phrases if phish else set()  # Phishing only phrases
        return self  # Allow chaining

    def predict(self, email) -> bool:  # True means flagged as phishing
        doms = email.url_domains | ({email.sender_domain} if email.sender_domain else set())  # Email domains
        if doms & self.blocklist:  # Known bad infrastructure
            return True  # Flag
        if self.use_phrases and len(shingles(email.text, self.n) & self.signatures) >= self.phrase_hits:  # Repeats a known phishing text
            return True  # Flag
        low = email.text.lower()  # Lowercase once
        return sum(1 for kw in GENERIC_KEYWORDS if re.search(r"\b" + re.escape(kw) + r"\b", low)) >= self.keyword_hits  # Keyword rule
