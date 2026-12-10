"""Loaders that turn different public email formats into a list of Email records."""  # Module docstring

import csv  # Reads the Kaggle CSV files
import json  # Reads and writes JSON Lines
import mailbox  # Reads mbox files such as the Nazario phishing corpus
import sys  # Needed to raise the CSV field size limit
from pathlib import Path  # Object oriented file paths

from .preprocess import Email, clean_body, extract_urls, parse_date, parse_raw_email  # Shared record type and helpers

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))  # Email bodies can exceed the default 128 KB CSV cell limit


def load_jsonl(path) -> list:  # Load our own JSON Lines format
    emails = []  # Output list
    with open(path, encoding="utf-8") as fh:  # Open the file as UTF 8 text
        for line in fh:  # One JSON object per line
            if not line.strip():  # Skip blank lines
                continue  # Next line
            d = json.loads(line)  # Parse JSON into a dict
            urls = d.get("urls") or extract_urls(f"{d.get('subject', '')} {d.get('body', '')}")  # Use stored URLs or extract them
            emails.append(Email(  # Build the record
                doc_id=str(d["doc_id"]),  # Identifier is required
                subject=d.get("subject", ""),  # Subject line
                body=d.get("body", ""),  # Body text
                sender=d.get("sender", ""),  # Sender header
                label=d.get("label", "unknown"),  # Class label
                source=d.get("source", Path(path).stem),  # Default the source to the file name
                campaign_id=d.get("campaign_id", ""),  # Optional scam family
                urls=urls,  # URL list
                date=d.get("date", ""),  # Optional ISO date
            ))
    return emails  # All records from the file


def save_jsonl(emails, path) -> None:  # Persist records as JSON Lines
    Path(path).parent.mkdir(parents=True, exist_ok=True)  # Make sure the folder exists
    with open(path, "w", encoding="utf-8") as fh:  # Open for writing
        for e in emails:  # Every record
            fh.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")  # One JSON object per line


def _norm_label(value) -> str:  # Map the many label spellings to phish or ham
    v = str(value).strip().lower()  # Normalise the raw value
    if v in ("1", "phish", "phishing", "spam", "true", "malicious"):  # Positive class spellings
        return "phish"  # Phishing or spam
    if v in ("0", "ham", "legit", "legitimate", "false", "safe"):  # Negative class spellings
        return "ham"  # Legitimate mail
    return "unknown"  # Anything else


def load_kaggle_csv(path, limit=None) -> list:  # Load one CSV from the Kaggle "Phishing Email Dataset"
    emails = []  # Output list
    stem = Path(path).stem  # File name without extension, e.g. Nazario
    with open(path, encoding="utf-8", errors="ignore", newline="") as fh:  # Tolerate odd bytes in old mail
        reader = csv.DictReader(line.replace("\0", "") for line in fh)  # Strip NUL bytes (old mail has them) and map rows to dicts
        for i, row in enumerate(reader):  # Walk every row with its index
            if limit and i >= limit:  # Optional cap for quick experiments
                break  # Stop reading
            row = {k.strip().lower(): (v or "") for k, v in row.items() if k}  # Lowercase headers and clean None
            raw_body = row.get("body") or row.get("text_combined") or row.get("text") or row.get("message") or ""  # Different files name the body differently
            if raw_body.lstrip().lower().startswith(("message-id:", "from:", "return-path:", "received:")):  # Full raw email in one cell (Kaggle Enron CSV)
                e = parse_raw_email(raw_body, doc_id=f"{stem}-{i}", label=_norm_label(row.get("label", "ham")), source=stem)  # Parse headers too
                emails.append(e)  # Keep it
                continue  # Next row
            urls = extract_urls(raw_body)[:50]  # The urls column is only a 0/1 flag, so extract real links from the body
            body = clean_body(raw_body)  # Drop quoted replies and signatures
            subject = row.get("subject", "")  # Subject may be missing (Ling, Enron)
            emails.append(Email(  # Build the record
                doc_id=f"{stem}-{i}",  # Unique id combining file and row
                subject=subject,  # Subject line
                body=body,  # Body text
                sender=row.get("sender", ""),  # Sender column
                label=_norm_label(row.get("label") or row.get("spam/ham") or ""),  # Normalised label (Enron-Spam calls the column Spam/Ham)
                source=stem,  # Source corpus name
                urls=urls,  # Extracted URLs
                date=parse_date(row.get("date", "")),  # Send date when the file has one
            ))
    return emails  # All rows from the file


def load_mbox(path, label="phish", limit=None, source=None) -> list:  # Load an mbox file (Nazario publishes these)
    emails = []  # Output list
    stem = Path(path).stem  # Use the file name as the source
    for i, msg in enumerate(mailbox.mbox(str(path))):  # Iterate messages lazily
        if limit and i >= limit:  # Optional cap
            break  # Stop reading
        raw = msg.as_string()  # Serialise back to RFC 822 text
        try:  # Malformed messages exist in old mbox files
            emails.append(parse_raw_email(raw, doc_id=f"{stem}-{i}", label=label, source=source or stem))  # Parse into a record
        except Exception:  # Skip unparseable messages
            continue  # Next message
    return emails  # All messages


def load_eml_dir(path, label="unknown", limit=None, source=None) -> list:  # Load a folder of single message files (SpamAssassin layout)
    emails = []  # Output list
    files = sorted(p for p in Path(path).rglob("*") if p.is_file() and not p.name.startswith(".")  # Every file recursively
                   and p.suffix.lower() not in (".md", ".cff", ".png", ".jpg", ".asc", ".sig", ".py", ".json", ".js"))  # Skip repo docs and images
    for i, f in enumerate(files):  # Walk files in a stable order
        if limit and i >= limit:  # Optional cap
            break  # Stop reading
        raw = f.read_text(encoding="utf-8", errors="ignore")  # Read the raw message
        try:  # A few real world files are badly malformed
            emails.append(parse_raw_email(raw, doc_id=f"{Path(path).name}-{f.name}", label=label, source=source or Path(path).name))  # Parse it
        except Exception as exc:  # Skip files the parser cannot handle
            print(f"  skipped {f.name}: {exc.__class__.__name__}")  # Report and continue
    return emails  # All messages


def load_any(path, **kwargs) -> list:  # Pick the loader from the file type
    p = Path(path)  # Wrap in a Path
    if p.is_dir():  # A directory of .eml or SpamAssassin files
        return load_eml_dir(p, **kwargs)  # Directory loader
    if p.suffix == ".jsonl":  # Our native format
        return load_jsonl(p)  # JSON Lines loader
    if p.suffix == ".csv":  # Kaggle format
        return load_kaggle_csv(p, limit=kwargs.get("limit"))  # CSV loader
    return load_mbox(p, **kwargs)  # Anything else is treated as mbox


def load_kaggle_csv_labelled(path, label, limit=None) -> list:  # CSV where every row has a known class (e.g. Enron is all ham)
    emails = load_kaggle_csv(path, limit=limit)  # Normal CSV load
    for e in emails:  # Each email
        if e.label == "unknown":  # File had no usable label column
            e.label = label  # Use the class we were told
    return emails  # Labelled emails
