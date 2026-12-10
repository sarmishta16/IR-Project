"""Controlled mutations that turn one email into a realistic campaign variant (used for evaluation)."""  # Module docstring

import random  # Random choices for mutations
import re  # Pattern based replacements

from .preprocess import URL_RE, Email, extract_urls  # URL pattern, record type and URL extractor

# Synonym table modelled on how phishing kits reword templates between waves
SYNONYMS = {  # word -> replacements
    "account": ["profile", "membership"], "verify": ["confirm", "validate"], "suspended": ["locked", "restricted", "on hold"],
    "immediately": ["right away", "as soon as possible", "promptly"], "click": ["tap", "select", "follow"],
    "update": ["refresh", "review"], "payment": ["billing", "transaction"], "password": ["passcode", "credentials"],
    "urgent": ["important", "critical", "time sensitive"], "customer": ["client", "user", "member"],
    "information": ["details", "data"], "secure": ["protected", "safe"], "notice": ["alert", "notification"],
    "hours": ["hrs"], "invoice": ["bill", "statement"], "package": ["parcel", "shipment"], "delivery": ["shipping", "dispatch"],
    "unusual": ["suspicious", "irregular"], "activity": ["sign in attempt", "access"], "link": ["button", "page"],
}
SYNONYMS.update({  # Wider vocabulary so the robustness test rewrites most content words, not just a few
    "free": ["complimentary", "no cost", "gratis"], "bonus": ["reward", "extra credit", "perk"], "win": ["score", "take home", "land"],
    "winner": ["lucky recipient", "selected player"], "prize": ["reward", "jackpot", "payout"], "offer": ["deal", "promotion", "proposal"],
    "exclusive": ["special", "members only", "private"], "claim": ["collect", "redeem", "grab"], "now": ["today", "right now", "at once"],
    "today": ["now", "this day", "before midnight"], "limited": ["restricted", "short"], "time": ["window", "period"],
    "spins": ["turns", "rounds", "plays"], "deposit": ["payment", "top up", "funding"], "required": ["needed", "necessary"],
    "money": ["cash", "funds"], "cash": ["money", "funds"], "earn": ["make", "pocket", "gain"], "million": ["fortune", "huge sum"],
    "congratulations": ["great news", "well done", "good news"], "selected": ["chosen", "picked"], "special": ["unique", "exclusive"],
    "order": ["purchase", "request"], "subscription": ["plan", "membership", "renewal"], "expired": ["lapsed", "ended", "run out"],
    "expire": ["lapse", "end", "run out"], "expires": ["lapses", "ends", "runs out"], "renew": ["extend", "reactivate"],
    "protection": ["security", "coverage", "defence"], "virus": ["malware", "threat"], "device": ["computer", "system", "machine"],
    "confirm": ["verify", "validate", "approve"], "validate": ["confirm", "check"], "login": ["sign in", "log on"], "sign": ["log"],
    "email": ["mailbox", "inbox", "e mail"], "mailbox": ["inbox", "email account"], "storage": ["space", "quota"],
    "full": ["at capacity", "maxed out"], "deleted": ["removed", "erased", "wiped"], "messages": ["emails", "mails"],
    "document": ["file", "paperwork"], "shared": ["sent", "forwarded"], "view": ["open", "see", "access"], "download": ["save", "get"],
    "bank": ["financial institution", "lender"], "transfer": ["transaction", "wire"], "refund": ["reimbursement", "repayment"],
    "receive": ["get", "obtain"], "received": ["got", "obtained"], "pending": ["waiting", "on hold", "outstanding"],
    "failed": ["was unsuccessful", "did not go through"], "attempt": ["try"], "address": ["details", "location"],
    "shipment": ["parcel", "package"], "fee": ["charge", "cost", "payment"], "pay": ["settle", "cover"], "loan": ["credit", "advance"],
    "approved": ["accepted", "granted", "cleared"], "credit": ["loan", "financing"], "debt": ["balance", "liability"],
    "health": ["wellness", "wellbeing"], "weight": ["body weight", "pounds"], "doctor": ["physician", "specialist"],
    "important": ["urgent", "critical", "vital"], "please": ["kindly"], "help": ["assist", "support"], "support": ["help desk", "assistance"],
    "team": ["department", "staff", "crew"], "service": ["platform", "system"], "access": ["entry", "use"], "restore": ["recover", "reinstate"],
    "locked": ["frozen", "blocked", "disabled"], "blocked": ["locked", "frozen"], "disabled": ["deactivated", "switched off"],
    "reward": ["bonus", "gift", "perk"], "gift": ["present", "reward"], "card": ["voucher", "coupon"], "discount": ["reduction", "saving"],
    "save": ["keep", "cut"], "price": ["cost", "rate"], "best": ["top", "finest"], "new": ["fresh", "latest"], "chance": ["opportunity", "shot"],
    "click": ["tap", "press", "select"], "here": ["below", "on this link"], "link": ["button", "page", "address"], "below": ["underneath", "here"],
    "dear": ["hello", "hi"], "user": ["member", "client", "account holder"], "verification": ["confirmation", "validation", "check"],
    "suspicious": ["unusual", "odd", "unrecognised"], "detected": ["spotted", "noticed", "found"], "security": ["safety", "protection"],
    "update": ["refresh", "revise", "renew"], "details": ["information", "data", "particulars"], "personal": ["private", "individual"],
})
PHRASES = [  # Phrase level rewrites applied before word swaps
    (r"\bclick here\b", ["use the button below", "follow this link", "tap here"]),
    (r"\bas soon as possible\b", ["without delay", "promptly", "right away"]),
    (r"\bno deposit required\b", ["nothing to pay upfront", "zero payment needed"]),
    (r"\bfree spins\b", ["bonus rounds", "complimentary turns"]),
    (r"\byour account\b", ["your profile", "the account you hold"]),
    (r"\bwithin (\d+) hours\b", ["in the next \\1 hours", "before \\1 hours pass"]),
    (r"\bthank you\b", ["thanks", "many thanks", "we appreciate it"]),
    (r"\bdo not\b", ["don't", "never"]), (r"\byou have\b", ["you've", "you now have"]),
]
FAKE_TLDS = ["xyz", "top", "info", "online", "site", "live", "click"]  # Cheap TLDs often used by phishing kits
BOILERPLATE = [  # Generic lines that kits append or prepend to change the text fingerprint
    "This is an automated message, please do not reply to this email.",
    "If you have already completed this step, please disregard this notice.",
    "For your protection, do not share this message with anyone.",
    "Reference number: {ref}.",
    "Copyright {year}. All rights reserved.",
    "Our support team is available 24/7 to assist you with any questions.",
    "Note: failure to respond may result in additional charges.",
]
BRANDS = [  # Brands phishing kits commonly impersonate; the robustness test swaps one for another
    "Microsoft", "Office 365", "Outlook", "OneDrive", "SharePoint", "DocuSign", "Adobe", "Dropbox", "PayPal", "Amazon",
    "Netflix", "Apple", "iCloud", "Google", "Gmail", "Facebook", "Instagram", "WhatsApp", "LinkedIn", "DHL", "FedEx", "UPS",
    "USPS", "Wells Fargo", "Chase", "Bank of America", "Citibank", "American Express", "Coinbase", "Binance", "MetaMask",
    "Norton", "McAfee", "Geek Squad", "Zoom", "Webmail", "Yahoo", "AT&T", "Verizon", "IRS", "HMRC",
    # Fictional brands used in the bundled sample
    "SecurePay", "ParcelXpress", "CloudVault", "StreamFlix", "MegaBank", "NorthTrust", "ShopNow", "PhotoGram", "CoinMax",
]
BRAND_RE = re.compile(r"\b(" + "|".join(re.escape(b) for b in sorted(BRANDS, key=len, reverse=True)) + r")\b", re.IGNORECASE)  # Longest first
FIRST_NAMES = ["Alex", "Jordan", "Priya", "Chen", "Maria", "Omar", "Taylor", "Sam", "Fatima", "Lucas"]  # Personalisation tokens


def _phrase_swap(text: str, rng: random.Random, rate: float) -> str:  # Rewrite common multi word phrases
    for pat, opts in PHRASES:  # Each phrase pattern
        if rng.random() < rate:  # Apply with the strength's probability
            text = re.sub(pat, lambda m: m.expand(rng.choice(opts)), text, flags=re.IGNORECASE)  # Substitute (keeps captured numbers)
    return text  # Rewritten text


def _synonym_swap(text: str, rng: random.Random, rate: float) -> str:  # Replace some words with synonyms
    def repl(m):  # Called for every matched word
        w = m.group(0)  # The matched word
        opts = SYNONYMS.get(w.lower())  # Possible replacements
        if not opts or rng.random() > rate:  # No synonym or not selected this time
            return w  # Keep the original
        new = rng.choice(opts)  # Pick a replacement
        return new.capitalize() if w[0].isupper() else new  # Preserve capitalisation
    return re.sub(r"[A-Za-z]+", repl, text)  # Apply to every word


def _rotate_urls(text: str, rng: random.Random) -> str:  # Move links to fresh infrastructure (same path, new domain)
    def repl(m):  # Called for every URL
        url = m.group(0)  # The original URL
        path = re.sub(r"^(?:https?://)?[^/]+", "", url)  # Keep the path the kit uses
        domain = f"{rng.choice(['secure', 'login', 'verify', 'account'])}-{rng.randint(100, 999)}.{rng.choice(FAKE_TLDS)}"  # New throwaway domain
        return f"http://{domain}{path}"  # Rebuilt URL
    return URL_RE.sub(repl, text)  # Replace every URL


def _shuffle_sentences(text: str, rng: random.Random) -> str:  # Reorder the middle sentences slightly
    sents = re.split(r"(?<=[.!?])\s+", text)  # Split on sentence boundaries
    if len(sents) > 3:  # Only worth it with enough sentences
        mid = sents[1:-1]  # Keep greeting and sign off in place
        i, j = rng.sample(range(len(mid)), 2)  # Two positions to swap
        mid[i], mid[j] = mid[j], mid[i]  # Swap them
        sents = [sents[0]] + mid + [sents[-1]]  # Reassemble
    return " ".join(sents)  # Back to text


def _change_numbers(text: str, rng: random.Random) -> str:  # New amounts, ticket ids, dates
    return re.sub(r"\d+", lambda m: str(rng.randint(10 ** (len(m.group(0)) - 1), 10 ** len(m.group(0)) - 1)), text)  # Same digit count


def _personalise(text: str, rng: random.Random) -> str:  # Add or change the recipient name
    name = rng.choice(FIRST_NAMES)  # Random first name
    if re.match(r"^(Dear|Hi|Hello)\b", text):  # Existing greeting
        return re.sub(r"^(Dear|Hi|Hello)\s+[^,\n]*", rf"\1 {name}", text, count=1)  # Replace the name in it
    return f"Dear {name},\n{text}"  # Otherwise add a greeting


def _drop_sentence(text: str, rng: random.Random) -> str:  # Remove one middle sentence
    sents = re.split(r"(?<=[.!?])\s+", text)  # Split into sentences
    if len(sents) > 3:  # Keep short emails intact
        del sents[rng.randrange(1, len(sents) - 1)]  # Delete one non boundary sentence
    return " ".join(sents)  # Back to text


def _add_boilerplate(text: str, rng: random.Random, n: int = 1) -> str:  # Append generic kit lines
    lines = rng.sample(BOILERPLATE, n)  # Pick n distinct lines
    lines = [ln.format(ref=rng.randint(10000, 99999), year=rng.randint(2019, 2026)) for ln in lines]  # Fill placeholders
    return text + " " + " ".join(lines)  # Append them


def _swap_brand(text: str, mapping: dict) -> str:  # Replace every impersonated brand with its assigned substitute
    return BRAND_RE.sub(lambda m: mapping.get(m.group(0).lower(), m.group(0)), text)  # Case insensitive lookup


def brand_mapping(text: str, rng: random.Random) -> dict:  # Choose a different brand for each brand found in the text
    found = {m.group(0).lower() for m in BRAND_RE.finditer(text)}  # Brands present
    return {b: rng.choice([x for x in BRANDS if x.lower() != b]) for b in found}  # Random other brand for each


def mutate(email: Email, strength: str = "medium", seed: int = 0, new_id: str = None, swap_brand: bool = False) -> Email:  # Produce one variant
    rng = random.Random(seed)  # Deterministic per seed
    rate = {"light": 0.15, "medium": 0.4, "heavy": 0.85}[strength]  # Synonym and phrase replacement probability
    subject, body = email.subject, email.body  # Start from the original
    if swap_brand:  # Proposal robustness test: a fake Microsoft reset becomes a fake DocuSign request
        mapping = brand_mapping(f"{subject} {body} {email.sender}", rng)  # One substitute per brand
        subject, body = _swap_brand(subject, mapping), _swap_brand(body, mapping)  # Swap in subject and body
    body = _personalise(body, rng)  # Always personalise
    body = _change_numbers(body, rng)  # Always change numbers
    subject = _change_numbers(subject, rng)  # Subjects often carry ticket numbers too
    body = _phrase_swap(body, rng, rate)  # Reword common phrases
    body = _synonym_swap(body, rng, rate)  # Reword the body
    subject = _synonym_swap(subject, rng, rate)  # Reword the subject
    if strength != "light" or rng.random() < 0.3:  # Most variants move to new infrastructure
        body = _rotate_urls(body, rng)  # New domains
    body = _add_boilerplate(body, rng, n={"light": 1, "medium": 1, "heavy": 2}[strength])  # Add generic kit lines
    if strength == "heavy":  # Heavy variants also restructure
        body = _drop_sentence(body, rng)  # Remove a sentence
        body = _shuffle_sentences(body, rng)  # Sentence order change
    sender = _swap_brand(email.sender, mapping) if swap_brand else email.sender  # Sender display name follows the brand swap
    if (strength == "heavy" or swap_brand) and "@" in sender:  # Heavy and brand swapped variants change the sending domain
        sender = re.sub(r"@[\w.-]+", f"@mail{rng.randint(1, 99)}.{rng.choice(FAKE_TLDS)}", sender)  # New sender domain
    return Email(doc_id=new_id or f"{email.doc_id}__{strength}{seed}", subject=subject, body=body, sender=sender,  # New record
                 label=email.label, source=email.source, campaign_id=email.campaign_id or email.doc_id,  # Keep ground truth link
                 urls=extract_urls(f"{subject} {body}"), date=email.date)  # Fresh URL list, same date
