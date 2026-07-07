"""Download raw Project Gutenberg texts with mirror fallback and retry.

The primary gutenberg.org domain is unreachable from some networks (verified
during development: connections simply time out from this machine, while
mirrors and the Gutendex metadata API work fine). Candidates are tried in
order -- primary site first, then mirrors -- so this degrades gracefully
regardless of which sources a given machine can actually reach.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path

PRIMARY_BASE = "https://www.gutenberg.org/files"
MIRROR_BASES = [
    "https://gutenberg.pglaf.org",
    # NOTE: aleph.gutenberg.org serves a certificate for aleph.pglaf.org
    # (a CN mismatch, verified via openssl s_client) -- using the hostname
    # its certificate actually matches, rather than the one that 404s on
    # every TLS handshake.
    "https://aleph.pglaf.org",
]
FILENAME_PATTERNS = ["{id}-0.txt", "{id}.txt", "{id}-8.txt"]
MAX_SWEEPS = 2
SWEEP_BACKOFF_SECONDS = 2.0
REQUEST_TIMEOUT_SECONDS = 8
USER_AGENT = "authorship-demo/0.1 (educational research project)"


class DownloadError(RuntimeError):
    """Raised when a book could not be fetched from any known source."""


def _mirror_dir_prefix(book_id: int) -> str:
    """Standard PG mirror layout: one directory per digit except the last.

    e.g. 1342 -> "1/3/4", 84 -> "8", single-digit ids -> "0".
    """
    digits = str(book_id)
    if len(digits) == 1:
        return "0"
    return "/".join(digits[:-1])


def _candidate_urls(book_id: int) -> list[str]:
    """Ordered by filename pattern first, then base, so the common case
    (the -0.txt edition, on whichever base actually answers) is tried
    across every base before falling back to rarer filename patterns --
    a dead base only costs one timeout per pattern, not three in a row."""
    prefix = _mirror_dir_prefix(book_id)
    bases = [PRIMARY_BASE] + [f"{base}/{prefix}" for base in MIRROR_BASES]
    urls = []
    for pattern in FILENAME_PATTERNS:
        for base in bases:
            urls.append(f"{base}/{book_id}/{pattern.format(id=book_id)}")
    return urls


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return response.read()


def _looks_like_gutenberg_text(data: bytes) -> bool:
    return b"PROJECT GUTENBERG" in data[:5000].upper()


def download_book(book_id: int, dest_dir: Path) -> Path:
    """Fetch book_id's plain-text edition, trying primary site then mirrors.

    Returns the path to the saved raw file. Raises DownloadError if every
    candidate URL fails (after retries) or none return recognizable content
    -- a deliberate validation gate so a bad download can't silently corrupt
    the training corpus.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{book_id}.txt"
    urls = _candidate_urls(book_id)
    errors = []
    for sweep in range(1, MAX_SWEEPS + 1):
        for url in urls:
            try:
                data = _fetch(url)
            except (urllib.error.URLError, OSError) as exc:
                errors.append(f"{url} (sweep {sweep}): {exc}")
                continue
            if _looks_like_gutenberg_text(data):
                dest_path.write_bytes(data)
                return dest_path
            errors.append(f"{url}: response did not look like a Gutenberg text")
        if sweep < MAX_SWEEPS:
            time.sleep(SWEEP_BACKOFF_SECONDS)
    raise DownloadError(
        f"Could not download book {book_id} from any source:\n" + "\n".join(errors)
    )
