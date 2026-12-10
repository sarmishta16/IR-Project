"""Indicator (IOC) retrieval: match on URL domains, exact URLs and sender domains."""  # Module docstring

from collections import defaultdict  # Postings lists keyed by indicator

# Free mail and URL shortener domains are shared by unrelated emails, so they get a low weight
COMMON_DOMAINS = frozenset({  # Domains that carry little evidence on their own
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "live.com", "icloud.com",  # Free mail
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly",  # URL shorteners
    "w3.org", "google.com", "microsoft.com", "apple.com",  # Ubiquitous links in templates and footers
})


class IndicatorIndex:  # Exact match index over email indicators of compromise
    WEIGHTS = {"url": 3.0, "url_domain": 2.0, "sender_domain": 1.5}  # Exact URL reuse is the strongest signal

    def __init__(self):  # Empty index
        self.postings = defaultdict(set)  # (kind, value) -> set of doc ids
        self.doc_indicators = {}  # doc id -> set of (kind, value) pairs

    @staticmethod  # Does not need the instance
    def indicators_of(email) -> set:  # Extract indicator pairs from one Email
        out = set()  # Collected indicators
        for u in email.urls:  # Every URL in the email
            out.add(("url", u.lower().rstrip("/")))  # Exact URL, lowercase and without trailing slash
        for d in email.url_domains:  # Every URL domain
            out.add(("url_domain", d))  # Domain indicator
        if email.sender_domain:  # Sender address present
            out.add(("sender_domain", email.sender_domain))  # Sender domain indicator
        return out  # Set of pairs

    def _weight(self, ind) -> float:  # Weight of a single indicator
        kind, value = ind  # Unpack the pair
        w = self.WEIGHTS[kind]  # Base weight by type
        domain = value if kind != "url" else ""  # Only domain kinds are checked against the common list
        if domain in COMMON_DOMAINS:  # Very common domain
            w *= 0.1  # Down weight it heavily
        df = len(self.postings.get(ind, ()))  # How many emails share this indicator
        return w / (1 + 0.1 * max(df - 1, 0))  # Indicators shared by many emails count a bit less

    def build(self, emails) -> "IndicatorIndex":  # Index a list of Email records
        for e in emails:  # Every email
            inds = self.indicators_of(e)  # Its indicators
            self.doc_indicators[e.doc_id] = inds  # Remember them
            for ind in inds:  # Each indicator
                self.postings[ind].add(e.doc_id)  # Add a posting
        return self  # Allow chaining

    def search(self, email, k: int = 10) -> list:  # Rank docs by weighted shared indicators
        q = self.indicators_of(email)  # Query indicators
        if not q:  # Email has no links and no sender
            return []  # Nothing to match on
        q_total = sum(self._weight(i) for i in q) or 1.0  # Maximum achievable score
        scores = defaultdict(float)  # Accumulator per doc
        for ind in q:  # Each query indicator
            w = self._weight(ind)  # Its weight
            for d in self.postings.get(ind, ()):  # Each doc sharing it
                scores[d] += w  # Add the weight
        ranked = [(d, s / q_total) for d, s in scores.items()]  # Normalise to 0..1
        return sorted(ranked, key=lambda x: -x[1])[:k]  # Best first

    def pair_score(self, email, doc_id) -> float:  # Normalised indicator score between a query and one doc
        q = self.indicators_of(email)  # Query indicators
        if not q:  # Nothing to compare
            return 0.0  # No evidence
        common = q & self.doc_indicators.get(doc_id, set())  # Shared indicators
        return sum(self._weight(i) for i in common) / (sum(self._weight(i) for i in q) or 1.0)  # Same normalisation as search()

    def strong_overlap(self, email, doc_id) -> bool:  # Does the doc reuse a distinctive URL or link domain
        common = self.indicators_of(email) & self.doc_indicators.get(doc_id, set())  # Shared indicators
        for kind, value in common:  # Each shared indicator
            if kind == "url":  # Exact same link is always strong evidence
                return True  # Reused infrastructure
            if kind == "url_domain" and value not in COMMON_DOMAINS:  # Same uncommon link domain
                return True  # Reused infrastructure
        return False  # Only weak or no overlap

    def shared(self, email, doc_id) -> list:  # Human readable list of shared indicators (for the UI)
        q = self.indicators_of(email)  # Query indicators
        common = q & self.doc_indicators.get(doc_id, set())  # Intersection with the matched doc
        return sorted(f"{kind}: {value}" for kind, value in common)  # Formatted strings
