"""Email parsing and text normalisation shared by every retrieval method."""  # Module docstring

import email  # Standard library parser for raw RFC 822 email messages
import html  # Used to unescape HTML entities such as &amp;
import re  # Regular expressions for URL, token and tag extraction
from dataclasses import dataclass, field  # Lightweight record type for parsed emails
from email import policy  # Modern email parsing policy that decodes headers nicely
from urllib.parse import urlparse  # Splits URLs into scheme, host, path

# Pattern that finds http(s) URLs and bare www. links inside text
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)
# Pattern that finds email addresses (used to pull the sender domain)
EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+\.)+[\w-]+", re.IGNORECASE)
# Pattern that strips HTML tags from HTML bodies
TAG_RE = re.compile(r"<[^>]+>")
# Pattern that splits text into alphanumeric word tokens
TOKEN_RE = re.compile(r"[a-z0-9]+")

# A compact English stopword list so we do not need NLTK downloads
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves dear hi hello regards thanks thank please
""".split())  # Split the multi line string into individual words and freeze it for fast lookups


@dataclass  # Auto generate __init__ and __repr__ for the record
class Email:  # Normalised representation of a single email
    doc_id: str  # Unique identifier of the email inside the corpus
    subject: str = ""  # Subject line text
    body: str = ""  # Plain text body
    sender: str = ""  # Raw From header value
    label: str = "unknown"  # "phish", "ham" or "unknown"
    source: str = ""  # Which corpus the email came from
    campaign_id: str = ""  # Scam family id (ground truth campaign cluster, used for evaluation and display)
    date: str = ""  # ISO 8601 send date when known (used for the time based split)
    urls: list = field(default_factory=list)  # URLs found in the email
    meta: dict = field(default_factory=dict)  # Any extra fields kept for display

    @property  # Computed attribute, not stored
    def text(self) -> str:  # Combined text used by text based retrievers
        return f"{self.subject}\n{self.body}"  # Subject first so it also gets indexed

    @property  # Computed attribute
    def sender_domain(self) -> str:  # Domain part of the sender address
        return extract_sender_domain(self.sender)  # Delegate to helper function

    @property  # Computed attribute
    def url_domains(self) -> set:  # Set of registrable looking domains of all URLs
        return {d for d in (url_domain(u) for u in self.urls) if d}  # Drop empty results

    def to_dict(self) -> dict:  # Serialise for JSON output and the web API
        return {  # Build a plain dictionary
            "doc_id": self.doc_id,  # Identifier
            "subject": self.subject,  # Subject line
            "body": self.body,  # Body text
            "sender": self.sender,  # Sender header
            "label": self.label,  # Class label
            "source": self.source,  # Source corpus
            "campaign_id": self.campaign_id,  # Scam family
            "date": self.date,  # Send date
            "urls": self.urls,  # Extracted URLs
        }


def strip_html(text: str) -> str:  # Turn HTML into readable plain text
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)  # Remove script and style blocks entirely
    text = TAG_RE.sub(" ", text)  # Remove every remaining tag
    return html.unescape(text)  # Convert entities like &amp; back to characters


QUOTE_START_RE = re.compile(  # Lines that start a quoted reply chain or forwarded message
    r"^(on .{0,120} wrote:|-{2,}\s*original message\s*-{2,}|-{2,}\s*forwarded message\s*-{2,}|from: .+ sent: )",
    re.IGNORECASE)
SIGNATURE_RE = re.compile(r"^(-- ?|_{5,}|sent from my (iphone|ipad|android|mobile))$", re.IGNORECASE)  # Common signature separators
MAX_BODY_CHARS = 6000  # Very long bodies (newsletters, attachments pasted as text) are truncated to keep indexing fast


def clean_body(text: str) -> str:  # Remove quoted reply chains and signatures, collapse whitespace
    kept = []  # Lines we keep
    for line in (text or "").splitlines():  # Walk the body line by line
        stripped = line.strip()  # Ignore surrounding spaces when matching
        if stripped.startswith(">"):  # Quoted text from an earlier message
            continue  # Drop it
        if QUOTE_START_RE.match(stripped) or SIGNATURE_RE.match(stripped):  # Start of a quoted chain or signature
            break  # Everything after it is not part of this email
        kept.append(stripped)  # Keep the line
    text = re.sub(r"[ \t]+", " ", "\n".join(kept))  # Collapse runs of spaces and tabs
    text = re.sub(r"\n{3,}", "\n\n", text).strip()  # Collapse blank lines
    return text[:MAX_BODY_CHARS]  # Truncate very long bodies


def parse_date(value) -> str:  # Turn a Date header or CSV date into ISO 8601 ("" when unparseable)
    from email.utils import parsedate_to_datetime  # RFC 2822 date parser
    if not value:  # Missing date
        return ""  # Unknown
    try:  # Most email dates are RFC 2822
        return parsedate_to_datetime(str(value)).replace(tzinfo=None).isoformat()  # Naive ISO string sorts correctly
    except Exception:  # Try a generic parser next
        pass  # Fall through
    try:  # pandas understands many formats
        import pandas as pd  # Imported lazily because only this fallback needs it
        ts = pd.to_datetime(str(value), errors="coerce", utc=True)  # Parse or NaT
        return "" if pd.isna(ts) else ts.tz_localize(None).isoformat()  # ISO string
    except Exception:  # Give up
        return ""  # Unknown


def extract_urls(text: str) -> list:  # Find all URLs in a block of text
    urls = [u.rstrip(".,;:!?") for u in URL_RE.findall(text or "")]  # Trim trailing punctuation
    seen, out = set(), []  # Track duplicates while keeping the original order
    for u in urls:  # Walk every candidate URL
        if u.lower() not in seen:  # Only keep the first occurrence
            seen.add(u.lower())  # Remember it case insensitively
            out.append(u)  # Keep the original casing
    return out  # Ordered unique URL list


TWO_LEVEL_SUFFIXES = frozenset(  # Country suffixes where the registrable domain has three labels
    f"{a}.{b}" for a in ("co", "com", "org", "net", "gov", "edu", "ac", "ne", "or", "go")
    for b in ("uk", "br", "au", "jp", "in", "nz", "za", "mx", "ar", "tr", "kr", "id", "my", "sg", "pk", "ng", "ke", "cn", "tw", "hk", "ua", "il", "pe", "co", "ve", "ph", "vn", "eg", "sa", "ae"))


def url_domain(url: str) -> str:  # Reduce a URL to its last two host labels
    if not url.lower().startswith("http"):  # urlparse needs a scheme to find the host
        url = "http://" + url  # Add a dummy scheme for bare www. links
    try:  # Malformed URLs (broken IPv6 brackets etc.) are common in phishing mail
        host = (urlparse(url).hostname or "").lower()  # Extract lowercase hostname
    except ValueError:  # urlparse refused it
        return ""  # No usable domain
    parts = [p for p in host.split(".") if p]  # Split into labels and drop empties
    if len(parts) >= 3 and ".".join(parts[-2:]) in TWO_LEVEL_SUFFIXES:  # e.g. shop.example.co.uk
        return ".".join(parts[-3:])  # Keep example.co.uk
    if len(parts) >= 2:  # Normal domain such as login.secure-pay.com
        return ".".join(parts[-2:])  # Keep secure-pay.com style registrable part
    return host  # IP addresses or single labels are returned unchanged


def extract_sender_domain(sender: str) -> str:  # Pull the domain out of a From header
    m = EMAIL_RE.search(sender or "")  # Find the first email address
    if not m:  # No address present
        return ""  # Nothing to return
    return m.group(0).split("@")[1].lower()  # Everything after the @ in lowercase


def normalize_text(text: str) -> str:  # Canonical form used before tokenising
    text = text or ""  # Guard against None
    text = URL_RE.sub(" URLTOKEN ", text)  # Replace URLs so changing links does not hide a match
    text = EMAIL_RE.sub(" EMAILTOKEN ", text)  # Replace addresses for the same reason
    text = re.sub(r"\d+", " NUM ", text)  # Collapse numbers (amounts, ticket ids) to one token
    return text.lower()  # Case fold everything


def tokenize(text: str, remove_stopwords: bool = True) -> list:  # Convert text to a token list
    tokens = TOKEN_RE.findall(normalize_text(text))  # Normalise then split into words
    if remove_stopwords:  # Optional stopword filtering
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]  # Drop stopwords and single chars
    return [light_stem(t) for t in tokens]  # Apply a tiny suffix stemmer


def light_stem(token: str) -> str:  # Very small suffix stripper (keeps the project dependency free)
    for suffix in ("ingly", "ations", "ation", "ments", "ment", "ness", "ings", "ing", "edly", "ed", "es", "ly", "s"):  # Ordered longest first
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:  # Only strip if a 3+ char stem remains
            return token[: -len(suffix)]  # Return the stem
    return token  # No suffix matched


def parse_raw_email(raw: str, doc_id: str, label: str = "unknown", source: str = "raw") -> Email:  # Parse an RFC 822 string
    if raw.startswith("From "):  # mbox style envelope line ("From sender date") is not a header
        raw = raw.split("\n", 1)[1] if "\n" in raw else ""  # Drop it so the real headers parse
    msg = email.message_from_string(raw, policy=policy.default)  # Let the standard library parse headers and MIME parts
    subject = str(msg.get("Subject", "") or "")  # Decoded subject header
    sender = str(msg.get("From", "") or "")  # Decoded From header
    plain_parts, html_parts = [], []  # Text collected from plain and HTML parts separately
    hrefs = []  # Link targets found in HTML parts
    for part in msg.walk() if msg.is_multipart() else [msg]:  # Iterate MIME parts (or the single part)
        ctype = part.get_content_type()  # e.g. text/plain or text/html
        if ctype not in ("text/plain", "text/html"):  # Skip attachments and images
            continue  # Move on to the next part
        try:  # Decoding can fail on malformed real world mail
            content = part.get_content()  # Decoded string content
        except Exception:  # Fall back to a raw payload decode
            payload = part.get_payload(decode=True) or b""  # Raw bytes
            content = payload.decode("utf-8", errors="ignore")  # Best effort decode
        if not isinstance(content, str):  # Some parts decode to bytes
            content = content.decode("utf-8", errors="ignore")  # Convert to text
        if ctype == "text/html":  # HTML part
            hrefs.extend(re.findall(r'href=["\']?([^"\' >]+)', content, re.I))  # Keep href targets so hidden link URLs survive
            html_parts.append(strip_html(content))  # Then the visible text
        else:  # Plain text part
            plain_parts.append(content)  # Keep as is
    body_parts = plain_parts or html_parts  # multipart/alternative repeats the text, so prefer plain and fall back to HTML
    body = clean_body("\n".join(body_parts))  # Join all text parts, then drop quotes and signatures
    urls = extract_urls("\n".join(hrefs + plain_parts + html_parts))[:50]  # Links from hrefs and text parts only (not attachments), capped
    return Email(doc_id=doc_id, subject=subject, body=body, sender=sender,  # Build the record
                 label=label, source=source, urls=urls, date=parse_date(msg.get("Date")))  # Remaining fields
