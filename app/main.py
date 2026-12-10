"""FastAPI web app: paste an email, get a "seen before?" verdict and ranked matches.

Run from the project root:
  uvicorn app.main:app --reload --port 8000
Then open http://127.0.0.1:8000
"""  # Module docstring with run instructions

import os  # Environment variable for a custom index path
import random  # Picks demo examples
import sys  # Path setup
from pathlib import Path  # File paths

from fastapi import FastAPI, HTTPException, Request  # Web framework pieces
from fastapi.responses import HTMLResponse  # HTML response type
from fastapi.staticfiles import StaticFiles  # Serves CSS and JS
from fastapi.templating import Jinja2Templates  # Renders the HTML page
from pydantic import BaseModel, Field  # Request body validation

ROOT = Path(__file__).resolve().parents[1]  # Project root
sys.path.insert(0, str(ROOT))  # Make phish_ir importable

from phish_ir.corpus import load_jsonl  # noqa: E402  Loader for the bundled sample
from phish_ir.engine import METHODS, SeenBeforeEngine  # noqa: E402  The engine
from phish_ir.mutate import mutate  # noqa: E402  Makes demo variants

INDEX_PATH = Path(os.environ.get("PHISH_INDEX", ROOT / "data" / "index.pkl"))  # Where the built index lives
SAMPLE_PATH = ROOT / "data" / "sample" / "emails.jsonl"  # Fallback data


def load_engine() -> SeenBeforeEngine:  # Load the saved index, or rebuild it from the processed data or the sample
    if INDEX_PATH.exists():  # Saved index available
        try:  # A pickle made with other library versions may not load
            print(f"Loading index from {INDEX_PATH}")  # Log
            return SeenBeforeEngine.load(INDEX_PATH)  # Fast path
        except Exception as exc:  # Version mismatch or corrupt file
            print(f"Could not load the saved index ({exc.__class__.__name__}); rebuilding it")  # Explain
    processed = [ROOT / "data" / "processed" / f"{s}.jsonl" for s in ("train", "val", "test")]  # Real data splits
    if all(p.exists() for p in processed):  # Real data prepared
        emails = [e for p in processed for e in load_jsonl(p)]  # Index every split for the demo
        print(f"Building the index from {len(emails)} processed emails (about a minute)")  # Log
    else:  # Nothing prepared yet
        emails = load_jsonl(SAMPLE_PATH)  # Bundled sample
        print("Building the index from the bundled sample")  # Log
    engine = SeenBeforeEngine().build(emails)  # Build every index (reuses cached embeddings)
    th = ROOT / "results" / "thresholds.json"  # Decision threshold chosen on the validation split
    if th.exists() and all(p.exists() for p in processed):  # Only meaningful for the real data
        import json  # Read the threshold file
        engine.threshold = json.loads(th.read_text())["ours"]  # Use the validated threshold
    engine.save(INDEX_PATH)  # Save for next time
    return engine  # Ready engine


app = FastAPI(title="Have I Seen This Phish Before?")  # Application object
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")  # CSS and JS
templates = Jinja2Templates(directory=ROOT / "app" / "templates")  # HTML templates
ENGINE = load_engine()  # Load once at startup


class CheckRequest(BaseModel):  # JSON body of /api/check
    text: str = Field(..., description="Email body, or a full raw email with headers")  # Required text
    subject: str = ""  # Optional subject
    sender: str = ""  # Optional From value
    method: str = "semantic"  # Ranking method (the proposal method)
    k: int = Field(5, ge=1, le=50)  # Number of results


@app.get("/", response_class=HTMLResponse)  # Home page
def index(request: Request):  # Render the single page UI
    return templates.TemplateResponse(request, "index.html", {"methods": METHODS, "stats": ENGINE.stats()})  # Pass methods and stats


@app.post("/api/check")  # Main search endpoint
def check(req: CheckRequest):  # Validate and run a query
    if req.method not in METHODS:  # Reject unknown methods
        raise HTTPException(400, f"method must be one of {METHODS}")  # Bad request
    if not req.text.strip() and not req.subject.strip():  # Nothing to search for
        raise HTTPException(400, "Provide some email text")  # Bad request
    return ENGINE.check(req.text, subject=req.subject, sender=req.sender, method=req.method, k=req.k)  # Engine answer


@app.post("/api/compare")  # Run every method on the same query
def compare(req: CheckRequest):  # Side by side comparison for the demo
    query = ENGINE.make_query(req.text, req.subject, req.sender)  # Parse once
    out = {}  # method -> top results
    for m in METHODS:  # Each method
        out[m] = [{"doc_id": d, "score": round(float(s), 4), "label": ENGINE.emails[d].label,  # Row fields
                   "campaign_id": ENGINE.emails[d].campaign_id, "subject": ENGINE.emails[d].subject}  # More fields
                  for d, s in ENGINE.rank(query, method=m, k=req.k)]  # Top k per method
    return out  # All runs


@app.get("/api/stats")  # Index statistics
def stats():  # Return engine stats
    return ENGINE.stats()  # Documents, vocabulary, labels


@app.get("/api/email/{doc_id}")  # Full stored email
def get_email(doc_id: str):  # Look up by id
    e = ENGINE.emails.get(doc_id)  # Find it
    if not e:  # Unknown id
        raise HTTPException(404, "not found")  # Not found
    return e.to_dict()  # Serialised email


@app.get("/api/example")  # Demo helper: generate a test email
def example(kind: str = "variant"):  # kind is variant or new
    if kind == "new":  # Something that should not match
        return {"subject": "Reading group this Monday",  # Benign unseen email
                "sender": "Priya <priya@university.edu>",  # Sender
                "text": "Hi all, our reading group meets Monday at 5pm to discuss PageRank and HITS. Bring questions about link analysis!"}  # Body
    sizes = {}  # family -> member count
    for e in ENGINE.emails.values():  # Count family sizes
        sizes[e.campaign_id] = sizes.get(e.campaign_id, 0) + 1  # Increment
    def readable(e):  # Skip junk demos (random hash busting strings, empty bodies)
        words = e.body.split()  # Whitespace tokens
        return len(words) >= 40 and sum(w.isalpha() and len(w) <= 12 for w in words) / len(words) > 0.6  # Mostly normal words
    phish = [e for e in ENGINE.emails.values() if e.label == "phish" and sizes.get(e.campaign_id, 0) >= 3 and readable(e)]  # Good demo sources
    phish = phish or [e for e in ENGINE.emails.values() if e.label == "phish"]  # Fallback: any phishing email
    src = random.choice(phish)  # Pick one at random
    v = mutate(src, strength="heavy", seed=random.randint(0, 10 ** 6), swap_brand=True)  # Reworded, brand swapped, new sender and link
    return {"subject": v.subject, "sender": v.sender, "text": v.body, "source_doc": src.doc_id,  # The variant and its answer key
            "source_family": src.campaign_id, "source_subject": src.subject}  # Ground truth family
