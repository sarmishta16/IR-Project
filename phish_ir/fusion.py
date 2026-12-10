"""Rank fusion methods that combine several ranked lists into one."""  # Module docstring

from collections import defaultdict  # Score accumulators


def reciprocal_rank_fusion(runs: dict, k: int = 60, weights: dict = None) -> list:  # Cormack et al. 2009 RRF
    weights = weights or {}  # Default every run to weight 1
    fused = defaultdict(float)  # doc id -> fused score
    for name, run in runs.items():  # Each ranked list, e.g. "bm25": [(doc, score), ...]
        w = weights.get(name, 1.0)  # Run weight
        for rank, (doc_id, _score) in enumerate(run, start=1):  # Ranks start at 1
            fused[doc_id] += w / (k + rank)  # RRF contribution only depends on rank
    return sorted(fused.items(), key=lambda x: -x[1])  # Best fused score first


def weighted_score_fusion(runs: dict, weights: dict = None) -> list:  # CombSUM over min max normalised scores
    weights = weights or {}  # Default weight 1
    fused = defaultdict(float)  # doc id -> fused score
    for name, run in runs.items():  # Each run
        if not run:  # Empty run contributes nothing
            continue  # Skip it
        scores = [s for _, s in run]  # Raw scores
        hi, lo = max(scores), min(scores)  # Range for normalisation
        span = (hi - lo) or 1.0  # Avoid division by zero when all scores are equal
        for doc_id, s in run:  # Each doc in the run
            fused[doc_id] += weights.get(name, 1.0) * (s - lo) / span  # Normalised, weighted contribution
    return sorted(fused.items(), key=lambda x: -x[1])  # Best first
