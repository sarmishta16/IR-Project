"""Download the public email corpora into data/raw/.

Sources:
  kaggle        Kaggle "Phishing Email Dataset" by naserabdullahalam (Nazario, Nigerian Fraud, SpamAssassin,
                Enron, Ling, CEAS_08 as CSV). Needs the kaggle CLI and ~/.kaggle/kaggle.json.
  nazario       Jose Nazario's phishing mbox files from monkey.org
  spamassassin  Apache SpamAssassin public corpus (easy ham + spam tarballs)

Usage:
  python scripts/download_corpora.py kaggle
  python scripts/download_corpora.py nazario --years 2022 2023 2024
  python scripts/download_corpora.py spamassassin
"""  # Module docstring with usage

import argparse  # Command line parsing
import shutil  # Checks whether the kaggle CLI is on PATH
import subprocess  # Runs the kaggle CLI
import tarfile  # Extracts SpamAssassin tarballs
import urllib.request  # Plain HTTP downloads
from pathlib import Path  # File paths

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"  # Download destination
KAGGLE_DATASET = "naserabdullahalam/phishing-email-dataset"  # Kaggle dataset slug
NAZARIO_URL = "https://monkey.org/~jose/phishing/phishing-{year}"  # Yearly mbox file pattern
SPAMASSASSIN = [  # Tarballs from the SpamAssassin public corpus
    "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",  # Legitimate mail
    "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",  # Spam and phishing
]


def fetch(url: str, dest: Path) -> bool:  # Download one file, returning success
    dest.parent.mkdir(parents=True, exist_ok=True)  # Create the folder
    if dest.exists():  # Do not download twice
        print(f"  already have {dest.name}")  # Tell the user
        return True  # Treat as success
    print(f"  downloading {url}")  # Progress message
    try:  # Network errors are common
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (IR course project)"})  # Some hosts block blank agents
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:  # Open the stream and the file
            shutil.copyfileobj(r, fh)  # Stream to disk
        return True  # Success
    except Exception as exc:  # Any failure
        print(f"  FAILED: {exc}. Download it in a browser and save it as {dest}")  # Manual fallback instructions
        if dest.exists():  # Remove a partial file
            dest.unlink()  # Delete it
        return False  # Failure


def kaggle() -> None:  # Download the combined Kaggle CSVs
    out = RAW / "kaggle"  # Destination folder
    if not shutil.which("kaggle"):  # CLI missing
        print("kaggle CLI not found. Run: pip install kaggle, put kaggle.json in ~/.kaggle, then retry.\n"  # Install instructions
              f"Or download manually from https://www.kaggle.com/datasets/{KAGGLE_DATASET} and unzip into {out}")  # Manual route
        return  # Stop
    out.mkdir(parents=True, exist_ok=True)  # Create the folder
    subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(out), "--unzip"], check=True)  # Download and unzip
    print(f"Saved CSVs to {out}: {[p.name for p in out.glob('*.csv')]}")  # List what arrived


def nazario(years) -> None:  # Download yearly Nazario mbox files
    for y in years:  # Each requested year
        fetch(NAZARIO_URL.format(year=y), RAW / "nazario" / f"phishing-{y}.mbox")  # Save with an .mbox suffix


def spamassassin() -> None:  # Download and extract SpamAssassin
    for url in SPAMASSASSIN:  # Each tarball
        dest = RAW / "spamassassin" / Path(url).name  # Local tarball path
        if fetch(url, dest):  # Downloaded successfully
            with tarfile.open(dest, "r:bz2") as tf:  # Open the bzip2 tarball
                tf.extractall(dest.parent, filter="data")  # Extract safely (blocks path traversal)
    print(f"Extracted to {RAW / 'spamassassin'} (folders easy_ham/ and spam/)")  # Where the files went


if __name__ == "__main__":  # Script entry point
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # Parser with the docstring
    ap.add_argument("source", choices=["kaggle", "nazario", "spamassassin", "all"])  # Which corpus
    ap.add_argument("--years", nargs="+", default=["2022", "2023", "2024"])  # Nazario years
    args = ap.parse_args()  # Parse argv
    if args.source in ("kaggle", "all"):  # Kaggle requested
        kaggle()  # Download it
    if args.source in ("nazario", "all"):  # Nazario requested
        nazario(args.years)  # Download it
    if args.source in ("spamassassin", "all"):  # SpamAssassin requested
        spamassassin()  # Download it
