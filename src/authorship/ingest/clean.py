"""Strip Project Gutenberg boilerplate and markup that would otherwise leak
non-authorial text (license terms, publisher prefaces, illustration
captions) into the training signal.
"""

from __future__ import annotations

import re

_START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
_END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
_ILLUSTRATION_RE = re.compile(r"\[\s*Illustration\b[^\]]*\]", re.IGNORECASE | re.DOTALL)
# Older-style PG transcriptions (esp. single-story editions) sometimes embed
# a plain-text credit line ("End of Project Gutenberg's X, by Y") inside the
# START/END boundary, ahead of the modern "*** END OF ... ***" marker.
_TRAILING_CREDIT_RE = re.compile(
    r"^\s*End of (?:the )?Project Gutenberg(?:'s)?.*$", re.IGNORECASE | re.MULTILINE
)
_BLANK_RUN_RE = re.compile(r"\n{3,}")


class CleaningError(ValueError):
    """Raised when expected Gutenberg structure (start/end markers) is missing."""


def strip_boilerplate(raw_text: str) -> str:
    """Return only the text between the PG start/end markers.

    Raises CleaningError if either marker is missing, rather than silently
    passing through unbounded (and possibly license/preface-laden) text.
    """
    start_match = _START_RE.search(raw_text)
    end_match = _END_RE.search(raw_text)
    if not start_match or not end_match:
        raise CleaningError(
            "Could not locate Project Gutenberg START/END markers; "
            "refusing to guess at document boundaries."
        )
    if start_match.end() >= end_match.start():
        raise CleaningError("START marker appears after END marker; malformed text.")
    return raw_text[start_match.end() : end_match.start()]


def remove_illustrations(text: str) -> str:
    return _ILLUSTRATION_RE.sub("", text)


def remove_trailing_credit_lines(text: str) -> str:
    return _TRAILING_CREDIT_RE.sub("", text)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _BLANK_RUN_RE.sub("\n\n", text)
    return text.strip()


def clean_text(raw_text: str) -> str:
    """Full cleaning pipeline: boilerplate -> credit lines -> illustrations -> whitespace."""
    text = strip_boilerplate(raw_text)
    text = remove_trailing_credit_lines(text)
    text = remove_illustrations(text)
    text = normalize_whitespace(text)
    return text
