"""Scam family assignment (heuristic labels) and embedding clustering used to check them."""  # Module docstring

from collections import Counter, defaultdict  # Counting and grouping

import numpy as np  # Vector maths

from .indicators import COMMON_DOMAINS  # Domains too common to link campaigns
from .minhash import MinHashLSH  # Near identical template detection

# Bulk mail and hosting domains that appear in unrelated campaigns, so they must never link emails
INFRA_DOMAINS = COMMON_DOMAINS | frozenset({
    "sendgrid.net", "amazonses.com", "mailchimp.com", "list-manage.com", "mcsv.net", "mandrillapp.com", "sparkpostmail.com",
    "googleusercontent.com", "googleapis.com", "firebaseapp.com", "web.app", "blogspot.com", "wixsite.com", "weebly.com",
    "000webhostapp.com", "github.io", "herokuapp.com", "azurewebsites.net", "windows.net", "sharepoint.com", "onmicrosoft.com",
    "amazonaws.com", "cloudfront.net", "ipfs.io", "dropboxusercontent.com", "docs.google.com", "forms.gle", "outlook.office.com",
    "office.com", "office365.com", "live.net", "yandex.ru", "mail.ru", "protonmail.com", "zoho.com", "gmx.com", "qq.com",
    "outlook.com", "bing.com", "github.com", "info.com", "awstrack.me", "is.gd", "bit.ly", "t.co", "goo.gl", "tinyurl.com",
    "facebook.com", "twitter.com", "instagram.com", "linkedin.com", "youtube.com", "whatsapp.com", "w3.org", "schema.org",
})


class UnionFind:  # Disjoint set forest for merging emails into families
    def __init__(self, n: int):  # n elements
        self.parent = list(range(n))  # Each element starts as its own root
        self.size = [1] * n  # Component sizes

    def find(self, x: int) -> int:  # Root of x with path halving
        while self.parent[x] != x:  # Walk up to the root
            self.parent[x] = self.parent[self.parent[x]]  # Point to the grandparent (path halving)
            x = self.parent[x]  # Move up
        return x  # Root

    def union(self, a: int, b: int, max_size: int) -> bool:  # Merge unless the result would be too large
        ra, rb = self.find(a), self.find(b)  # Roots
        if ra == rb:  # Already together
            return False  # Nothing to do
        if self.size[ra] + self.size[rb] > max_size:  # Guard against one giant family
            return False  # Refuse the merge
        if self.size[ra] < self.size[rb]:  # Union by size keeps trees shallow
            ra, rb = rb, ra  # Swap so ra is larger
        self.parent[rb] = ra  # Attach the smaller tree
        self.size[ra] += self.size[rb]  # Update the size
        return True  # Merged


def assign_families(phish, jaccard_threshold: float = 0.5, max_domain_df: int = 50, max_family: int = 300,
                    prefix: str = "fam") -> dict:  # Proposal step 5: shared sender domain, shared link domain or near identical template
    """Returns doc_id -> family id and sets email.campaign_id in place."""  # Docstring
    n = len(phish)  # Number of phishing emails
    uf = UnionFind(n)  # Fresh disjoint sets
    lsh = MinHashLSH()  # Near identical template detector
    pos = {e.doc_id: i for i, e in enumerate(phish)}  # doc id -> position in the list
    for i, e in enumerate(phish):  # Template links
        for d, score in lsh.query(e.text, k=50, exhaustive_fallback=False):  # Candidates already inserted
            if score >= jaccard_threshold:  # Same template
                uf.union(i, pos[d], max_family)  # Merge with it
        lsh.add(e.doc_id, e.text)  # Insert after querying so each pair is checked once
    postings = defaultdict(list)  # Domain -> email positions
    for i, e in enumerate(phish):  # Domain links
        doms = set(e.url_domains)  # Link domains
        if e.sender_domain:  # Sender domain if present
            doms.add(e.sender_domain)  # Add it
        for d in doms:  # Each domain
            if d not in INFRA_DOMAINS and "." in d:  # Skip shared infrastructure and junk
                postings[d].append(i)  # Record the posting
    for d, members in postings.items():  # Each distinctive domain
        if 2 <= len(members) <= max_domain_df:  # Shared by a plausible campaign sized group
            for j in members[1:]:  # Chain them together
                uf.union(members[0], j, max_family)  # Merge
    roots = Counter(uf.find(i) for i in range(n))  # Family sizes by root
    order = {r: k for k, (r, _) in enumerate(roots.most_common())}  # Largest family gets id 0
    out = {}  # doc_id -> family id
    for i, e in enumerate(phish):  # Each email
        fid = f"{prefix}{order[uf.find(i)]:05d}"  # Stable readable id
        e.campaign_id = fid  # Store on the email
        out[e.doc_id] = fid  # And in the mapping
    return out  # Mapping


def family_names(emails) -> dict:  # Human readable name per family: its most common subject
    subjects = defaultdict(Counter)  # family -> subject counts
    for e in emails:  # Each email
        if e.campaign_id and e.label == "phish":  # Only phishing families
            subjects[e.campaign_id][(e.subject or "(no subject)").strip()[:70]] += 1  # Count the subject
    return {f: c.most_common(1)[0][0] for f, c in subjects.items()}  # Most common subject per family


def cluster_embeddings(vectors: np.ndarray, n_clusters: int, seed: int = 42) -> np.ndarray:  # Proposal component 6
    from sklearn.cluster import MiniBatchKMeans  # Scales to tens of thousands of vectors
    n_clusters = max(2, min(n_clusters, len(vectors) - 1))  # Valid cluster count
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=2048, n_init=3)  # Spherical k means on unit vectors
    return km.fit_predict(vectors)  # Cluster id per vector


def compare_clusterings(heuristic_labels, cluster_labels) -> dict:  # Agreement between family labels and embedding clusters
    from sklearn import metrics  # Clustering metrics
    return {  # Several complementary scores
        "ARI": round(metrics.adjusted_rand_score(heuristic_labels, cluster_labels), 4),  # Pair counting agreement, chance corrected
        "NMI": round(metrics.normalized_mutual_info_score(heuristic_labels, cluster_labels), 4),  # Shared information
        "homogeneity": round(metrics.homogeneity_score(heuristic_labels, cluster_labels), 4),  # Each cluster holds one family
        "completeness": round(metrics.completeness_score(heuristic_labels, cluster_labels), 4),  # Each family sits in one cluster
    }
