"""Download the PDFs listed in data/catalogue.csv into data/pdfs/. Owner: P4.

Run: uv run python scripts/download_papers.py

For each catalogue row, fetch ``url`` to ``data/pdfs/<filename>``. Skips files that
already exist and start with %PDF. Only http(s) URLs are fetched; filenames must look
like ``P<n>.pdf``; downloads that are not PDFs or exceed 50 MB are deleted and reported.
PDFs are not committed (see .gitignore); only the catalogue and this script are.
"""

from __future__ import annotations

import csv
import re
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "data" / "catalogue.csv"
PDF_DIR = ROOT / "data" / "pdfs"

USER_AGENT = "ResearchIQ-downloader/0.1"
TIMEOUT_S = 60
PAUSE_S = 1.0
MAX_BYTES = 50 * 1024 * 1024
FILENAME_RE = re.compile(r"^P\d+\.pdf$")
CHUNK = 64 * 1024


def is_pdf(path: Path) -> bool:
    """True if the file exists and starts with the %PDF magic bytes."""
    try:
        with path.open("rb") as fh:
            return fh.read(4) == b"%PDF"
    except OSError:
        return False


def download(url: str, dest: Path) -> str | None:
    """Download url to dest. Return None on success or a short reason on failure (dest removed)."""
    if urlparse(url).scheme not in ("http", "https"):
        return "only http(s) URLs are allowed"
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp, tmp.open("wb") as out:  # noqa: S310 (scheme checked)
            total = 0
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                total += len(block)
                if total > MAX_BYTES:
                    raise ValueError("larger than 50 MB")
                out.write(block)
        if not is_pdf(tmp):
            raise ValueError("response is not a PDF")
        tmp.replace(dest)
        return None
    except Exception as exc:  # one bad download never stops the rest
        tmp.unlink(missing_ok=True)
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        return reason


def main() -> int:
    """Fetch each catalogue row's url to data/pdfs/<filename> and print a summary."""
    if not CATALOGUE.is_file():
        print(f"Catalogue not found: {CATALOGUE.relative_to(ROOT)}")
        return 1
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    with CATALOGUE.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    ok: list[str] = []
    skipped: list[str] = []
    failed: list[tuple[str, str]] = []
    fetched_any = False

    for row in rows:
        pid = (row.get("paper_id") or "?").strip()
        filename = (row.get("filename") or "").strip()
        url = (row.get("url") or "").strip()
        if not FILENAME_RE.match(filename):
            failed.append((pid, "filename must match P<n>.pdf"))
            continue
        dest = PDF_DIR / filename
        if dest.exists() and is_pdf(dest):
            skipped.append(filename)
            continue
        if fetched_any:
            time.sleep(PAUSE_S)
        fetched_any = True
        print(f"Downloading {pid} -> {filename} ...", flush=True)
        reason = download(url, dest)
        if reason is None:
            ok.append(filename)
        else:
            dest.unlink(missing_ok=True)
            failed.append((pid, reason))

    print(f"\nDownloaded: {len(ok)}  Already present: {len(skipped)}  Failed: {len(failed)}  (of {len(rows)})")
    for pid, reason in failed:
        print(f"  FAILED {pid}: {reason}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
