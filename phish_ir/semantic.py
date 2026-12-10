"""Dense semantic retrieval: sentence transformer embeddings with FAISS, or an offline LSA fallback."""  # Module docstring

import numpy as np  # Dense vector maths

from .preprocess import normalize_text  # Same normalisation as the lexical side

import os  # Environment variable for the ONNX model folder
from pathlib import Path  # File paths

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Small, fast, good quality English embedding model
ONNX_DIR = Path(os.environ.get("PHISH_ONNX_MODEL", Path(__file__).resolve().parents[1] / "models" / "all-MiniLM-L6-v2-onnx"))  # Bundled ONNX export


CACHE_DIR = Path(os.environ.get("PHISH_EMB_CACHE", Path(__file__).resolve().parents[1] / "data" / "emb_cache"))  # Saved document vectors


def text_key(text: str) -> str:  # Stable key for a text in the embedding cache
    import hashlib  # Hashing
    return hashlib.sha1(" ".join(str(text).split())[:2000].encode("utf-8", "ignore")).hexdigest()  # Same truncation as encoding


def load_cache(backend: str) -> dict:  # Read every cached shard for a backend
    cache = {}  # key -> vector
    for f in sorted(CACHE_DIR.glob(f"{backend}_*.npz")) if CACHE_DIR.exists() else []:  # Each shard
        z = np.load(f, allow_pickle=False)  # Arrays: keys and vecs
        cache.update(zip(z["keys"].tolist(), z["vecs"]))  # Merge
    return cache  # Possibly empty


class OnnxMiniLM:  # all-MiniLM-L6-v2 run with onnxruntime (no PyTorch, no download needed)
    def __init__(self, model_dir=ONNX_DIR, max_len: int = 256):  # Load tokenizer and model
        import onnxruntime as ort  # Inference engine
        from tokenizers import Tokenizer  # Fast WordPiece tokenizer
        self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))  # Same tokenizer as the original model
        self.tok.enable_truncation(max_len)  # MiniLM was trained on up to 256 tokens
        self.tok.enable_padding()  # Pad batches to equal length
        self.sess = ort.InferenceSession(str(Path(model_dir) / "model.onnx"), providers=["CPUExecutionProvider"])  # Load the graph
        self.inputs = [i.name for i in self.sess.get_inputs()]  # Expected input names

    def encode(self, texts, batch_size: int = 32, **_) -> np.ndarray:  # Same signature as SentenceTransformer.encode
        out = []  # Batches of vectors
        for i in range(0, len(texts), batch_size):  # Walk the texts in batches
            enc = self.tok.encode_batch(list(texts[i:i + batch_size]))  # Tokenise the batch
            ids = np.array([e.ids for e in enc], dtype=np.int64)  # Token ids
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)  # 1 for real tokens, 0 for padding
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}  # Model inputs
            hidden = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]  # Token embeddings
            vec = (hidden * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)  # Mean pooling over real tokens
            out.append(vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12))  # L2 normalise
        return np.vstack(out).astype("float32")  # One matrix


class SemanticIndex:  # Vector index over email embeddings
    def __init__(self, backend: str = "auto", model_name: str = DEFAULT_MODEL, lsa_dims: int = 128):  # Configuration
        self.requested = backend  # "auto", "onnx", "sbert" or "lsa"
        self.model_name = model_name  # Hugging Face model id for SBERT
        self.lsa_dims = lsa_dims  # Number of latent dimensions for the LSA fallback
        self.backend = None  # The backend actually in use, decided in build()
        self.doc_ids = []  # External ids in vector order
        self.vectors = None  # Normalised document matrix (numpy fallback search)
        self.faiss_index = None  # FAISS index when faiss is installed
        self._model = None  # Loaded SBERT model
        self._vectorizer = None  # TF-IDF vectorizer for LSA
        self._svd = None  # Truncated SVD for LSA

    def _try_sbert(self) -> bool:  # Attempt to load sentence transformers
        try:  # Import and download can both fail offline
            from sentence_transformers import SentenceTransformer  # Optional heavy dependency
            self._model = SentenceTransformer(self.model_name)  # Downloads the model on first use
            return True  # Success
        except Exception as exc:  # Missing package or no network
            print(f"[semantic] SBERT unavailable ({exc.__class__.__name__}); using LSA fallback")  # Explain the fallback
            return False  # Signal failure

    def _try_onnx(self) -> bool:  # Attempt to load the bundled ONNX MiniLM
        try:  # Needs onnxruntime, tokenizers and the model files
            self._model = OnnxMiniLM()  # Load it
            return True  # Success
        except Exception as exc:  # Anything missing
            print(f"[semantic] ONNX model unavailable ({exc.__class__.__name__}: {exc})")  # Explain
            return False  # Signal failure

    def _encode(self, texts) -> np.ndarray:  # Turn texts into L2 normalised vectors
        if self.backend in ("sbert", "onnx"):  # Neural models read natural text, so keep casing, links and numbers
            texts = [" ".join(str(t).split())[:2000] for t in texts]  # Collapse whitespace; 2000 chars covers the 256 token window
            vecs = self._model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)  # Batch encode
            return np.asarray(vecs, dtype="float32")  # FAISS expects float32
        texts = [normalize_text(t)[:4000] for t in texts]  # LSA: normalise and truncate very long bodies
        vecs = self._svd.transform(self._vectorizer.transform(texts))  # LSA projection of TF-IDF vectors
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)  # Row lengths
        return (vecs / np.maximum(norms, 1e-12)).astype("float32")  # Normalise so dot product equals cosine

    def _encode_docs(self, texts) -> np.ndarray:  # Encode documents, reusing the on disk cache for neural backends
        if self.backend == "lsa":  # LSA depends on the fitted corpus, so never cache it
            return self._encode(texts)  # Encode directly
        cache = load_cache(self.backend)  # Previously computed vectors
        keys = [text_key(t) for t in texts]  # Cache keys
        missing = [i for i, k in enumerate(keys) if k not in cache]  # Texts still to encode
        if missing:  # Encode only what is new
            print(f"[semantic] encoding {len(missing)} of {len(texts)} documents ({len(texts) - len(missing)} cached)")  # Progress
            new = self._encode([texts[i] for i in missing])  # Encode them
            for i, v in zip(missing, new):  # Store in memory
                cache[keys[i]] = v  # Add to the cache
        return np.vstack([cache[k] for k in keys]).astype("float32")  # Matrix in document order

    def build(self, docs) -> "SemanticIndex":  # docs is a list of (doc_id, text)
        self.doc_ids = [d for d, _ in docs]  # Keep the id order
        texts = [t for _, t in docs]  # Texts in the same order
        if self.requested in ("auto", "onnx") and self._try_onnx():  # Prefer the bundled ONNX MiniLM (works offline)
            self.backend = "onnx"  # Record the choice
        elif self.requested in ("auto", "sbert") and self._try_sbert():  # Then sentence transformers (downloads the model)
            self.backend = "sbert"  # Record the choice
        else:  # Offline or explicitly requested LSA
            from sklearn.decomposition import TruncatedSVD  # Latent semantic analysis
            from sklearn.feature_extraction.text import TfidfVectorizer  # Sparse TF-IDF features
            self.backend = "lsa"  # Record the choice
            self._vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=1, ngram_range=(1, 2), stop_words="english")  # Unigrams and bigrams
            X = self._vectorizer.fit_transform([normalize_text(t) for t in texts])  # Fit on the corpus
            dims = max(2, min(self.lsa_dims, X.shape[1] - 1, X.shape[0] - 1))  # SVD rank must be below both matrix sizes
            self._svd = TruncatedSVD(n_components=dims, random_state=42).fit(X)  # Learn latent topics
        self.vectors = self._encode_docs(texts)  # Embed every document (reusing cached vectors)
        try:  # FAISS is optional
            import faiss  # Facebook AI Similarity Search
            self.faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])  # Exact inner product index (cosine on unit vectors)
            self.faiss_index.add(self.vectors)  # Add all document vectors
        except ImportError:  # Not installed
            self.faiss_index = None  # Use numpy brute force instead
        return self  # Allow chaining

    def __getstate__(self):  # Called by pickle when saving the index
        state = self.__dict__.copy()  # Shallow copy of all attributes
        state["_model"] = None  # The SBERT model is large; reload it from the cache instead of pickling it
        state["faiss_index"] = None  # FAISS objects are not picklable; rebuild from vectors on load
        state.pop("_qcache", None)  # Do not persist the query cache
        state.pop("_pos", None)  # Rebuilt lazily
        return state  # What actually gets pickled

    def __setstate__(self, state):  # Called by pickle when loading the index
        self.__dict__.update(state)  # Restore every attribute
        if self.backend == "sbert":  # Neural backend needs its model back
            self._try_sbert()  # Reload from the local Hugging Face cache
        elif self.backend == "onnx":  # ONNX backend
            self._try_onnx()  # Reload the bundled model
        try:  # Rebuild FAISS if available
            import faiss  # Optional dependency
            self.faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])  # Fresh exact index
            self.faiss_index.add(self.vectors)  # Re add stored vectors
        except ImportError:  # Not installed
            self.faiss_index = None  # Numpy search will be used

    def encode_query(self, text: str) -> np.ndarray:  # Embed one query, cached so repeated calls are free
        cache = self.__dict__.setdefault("_qcache", {})  # Small per process cache (created lazily, also after unpickling)
        if text not in cache:  # Not embedded yet
            if len(cache) > 512:  # Keep memory bounded
                cache.clear()  # Simple reset
            cache[text] = self._encode([text])[0]  # Store the unit vector
        return cache[text]  # Cached vector

    def similarity(self, query: str, doc_id: str) -> float:  # Cosine between a query and one indexed document
        pos = self.__dict__.get("_pos") or self.__dict__.setdefault("_pos", {d: i for i, d in enumerate(self.doc_ids)})  # id -> row
        return float(self.vectors[pos[doc_id]] @ self.encode_query(query))  # Dot product of unit vectors

    def search(self, query: str, k: int = 10) -> list:  # Return (doc_id, cosine) pairs
        q = self.encode_query(query)[None, :]  # Embed the query (cached), shape (1, dim)
        k = min(k, len(self.doc_ids))  # Cannot return more docs than exist
        if self.faiss_index is not None:  # Fast path
            scores, idx = self.faiss_index.search(q, k)  # Top k by inner product
            return [(self.doc_ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]  # Map back to ids
        sims = self.vectors @ q[0]  # Cosine similarity with every document
        top = np.argsort(-sims)[:k]  # Indices of the best k
        return [(self.doc_ids[i], float(sims[i])) for i in top]  # Map back to ids
