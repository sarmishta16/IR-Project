"""Near duplicate detection with word shingles, MinHash signatures and LSH banding."""  # Module docstring

import zlib  # crc32 gives a fast, stable 32 bit hash for shingles
from collections import defaultdict  # Buckets for the LSH tables

import numpy as np  # Vectorised min hashing

from .preprocess import tokenize  # Same token stream as the other retrievers

MERSENNE_PRIME = (1 << 61) - 1  # Large prime for universal hashing (a*x + b) mod p
MAX_HASH = (1 << 32) - 1  # Shingle hashes are 32 bit, so keep signatures in that range


def shingles(text: str, k: int = 3) -> set:  # Set of hashed word k grams
    toks = tokenize(text, remove_stopwords=False)  # Keep stopwords: word order matters for near duplicates
    if len(toks) < k:  # Very short text
        return {zlib.crc32(" ".join(toks).encode())} if toks else set()  # Treat the whole text as one shingle
    return {zlib.crc32(" ".join(toks[i:i + k]).encode()) for i in range(len(toks) - k + 1)}  # Slide a window of k words


def jaccard(a: set, b: set) -> float:  # Exact Jaccard similarity of two shingle sets
    if not a or not b:  # Empty sets have no overlap
        return 0.0  # Define it as zero
    return len(a & b) / len(a | b)  # Intersection over union


class MinHashLSH:  # Index that finds candidate near duplicates in sub linear time
    def __init__(self, num_perm: int = 128, bands: int = 32, shingle_k: int = 3, seed: int = 42):  # Configuration
        assert num_perm % bands == 0, "num_perm must be divisible by bands"  # Each band needs equal rows
        self.num_perm = num_perm  # Number of hash functions (signature length)
        self.bands = bands  # Number of LSH bands
        self.rows = num_perm // bands  # Rows per band; threshold is about (1/bands)^(1/rows)
        self.k = shingle_k  # Shingle size in words
        rng = np.random.RandomState(seed)  # Reproducible random hash parameters
        self.a = rng.randint(1, MERSENNE_PRIME, size=num_perm, dtype=np.uint64)  # Multipliers of the hash family
        self.b = rng.randint(0, MERSENNE_PRIME, size=num_perm, dtype=np.uint64)  # Offsets of the hash family
        self.tables = [defaultdict(list) for _ in range(bands)]  # One hash table per band
        self.signatures = {}  # doc_id -> signature array
        self.shingle_sets = {}  # doc_id -> exact shingle set (for re ranking candidates)

    def signature(self, sh: set) -> np.ndarray:  # Compute the MinHash signature of a shingle set
        if not sh:  # Empty documents
            return np.full(self.num_perm, MAX_HASH, dtype=np.uint64)  # All maximum values
        x = np.fromiter(sh, dtype=np.uint64)  # Shingle hashes as a vector
        # Apply every hash function to every shingle at once: shape (num_perm, num_shingles)
        hv = (np.outer(self.a, x) + self.b[:, None]) % np.uint64(MERSENNE_PRIME) & np.uint64(MAX_HASH)
        return hv.min(axis=1)  # The minimum per hash function is the MinHash value

    def _band_keys(self, sig: np.ndarray):  # Split a signature into hashable band keys
        for i in range(self.bands):  # Each band
            yield i, sig[i * self.rows:(i + 1) * self.rows].tobytes()  # Band index and its bytes

    def add(self, doc_id: str, text: str) -> None:  # Insert a document
        sh = shingles(text, self.k)  # Its shingles
        sig = self.signature(sh)  # Its signature
        self.signatures[doc_id] = sig  # Store the signature
        self.shingle_sets[doc_id] = sh  # Store the exact set
        for i, key in self._band_keys(sig):  # Every band
            self.tables[i][key].append(doc_id)  # Put the doc in that band bucket

    def build(self, docs) -> "MinHashLSH":  # Bulk insert (doc_id, text) pairs
        for doc_id, text in docs:  # Every document
            self.add(doc_id, text)  # Insert it
        return self  # Allow chaining

    def query(self, text: str, k: int = 10, exhaustive_fallback: bool = True) -> list:  # Find near duplicates
        sh = shingles(text, self.k)  # Query shingles
        sig = self.signature(sh)  # Query signature
        candidates = set()  # Docs sharing at least one band bucket
        for i, key in self._band_keys(sig):  # Each band
            candidates.update(self.tables[i].get(key, ()))  # Collect bucket members
        if len(candidates) < k and exhaustive_fallback:  # LSH found too few candidates (heavily mutated query)
            candidates = set(self.signatures)  # Fall back to scanning every document (fine at course scale)
        scored = []  # (doc_id, similarity)
        for d in candidates:  # Each candidate
            exact = jaccard(sh, self.shingle_sets[d])  # Exact Jaccard re ranks the LSH candidates accurately
            if exact > 0:  # Ignore candidates with no shared shingles at all
                scored.append((d, exact))  # Keep the candidate with its score
        return sorted(scored, key=lambda x: -x[1])[:k]  # Highest similarity first
