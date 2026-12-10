"""Smoke tests: run with  python -m pytest -q"""  # Module docstring

import sys  # Path setup
from pathlib import Path  # File paths

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

import pytest  # noqa: E402  Test framework

from phish_ir import SeenBeforeEngine  # noqa: E402  Engine
from phish_ir.corpus import load_jsonl  # noqa: E402  Loader
from phish_ir.evaluation import average_precision, ndcg_at_k, reciprocal_rank  # noqa: E402  Metrics
from phish_ir.mutate import mutate  # noqa: E402  Variant generator
from phish_ir.preprocess import extract_urls, tokenize, url_domain  # noqa: E402  Text helpers


@pytest.fixture(scope="module")  # Build once for all tests in this file
def engine():  # Engine over the bundled sample
    return SeenBeforeEngine(semantic_backend="lsa").build(load_jsonl(ROOT / "data" / "sample" / "emails.jsonl"), verbose=False)  # LSA keeps tests offline


def test_preprocess():  # Text helpers behave as expected
    assert url_domain("http://login.secure-pay.com/x") == "secure-pay.com"  # Registrable domain
    assert extract_urls("go to http://a.com/x. now") == ["http://a.com/x"]  # Trailing dot trimmed
    assert "num" in tokenize("pay $200 today")  # Numbers collapse to one placeholder token


def test_metrics():  # Metric formulas on a hand checked example
    ranked, rel = ["a", "x", "b"], {"a", "b"}  # Relevant docs at ranks 1 and 3
    assert average_precision(ranked, rel) == pytest.approx((1 / 1 + 2 / 3) / 2)  # AP by hand
    assert reciprocal_rank(ranked, rel) == 1.0  # First hit at rank 1
    assert 0 < ndcg_at_k(ranked, rel, 3) < 1  # Not ideal ordering


@pytest.mark.parametrize("method", ["tfidf", "bm25", "minhash", "semantic", "hybrid", "hybrid_weighted"])  # Every text method
def test_variant_found(engine, method):  # A mutated known phish retrieves its campaign at rank 1
    src = engine.emails["c01_securepay_suspend_p0"]  # Known source email
    q = mutate(src, "medium", seed=11)  # Variant of it
    top = engine.rank(q, method=method, k=1)[0][0]  # Best hit
    assert engine.emails[top].campaign_id == src.campaign_id  # Same campaign


def test_verdicts(engine):  # Verdicts on a seen variant and an unseen email
    src = engine.emails["c11_bank_otp_p0"]  # Known phish
    q = mutate(src, "light", seed=5)  # Light variant
    assert engine.check(q.body, subject=q.subject, sender=q.sender)["verdict"] != "NEW"  # Must be flagged
    benign = engine.check("Our reading group meets Monday to discuss PageRank and HITS link analysis.")  # Unrelated email
    assert benign["verdict"] == "NEW"  # Must not be flagged
