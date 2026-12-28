"""Remove personal details from transcripts before modeling or sending text to an LLM."""

from __future__ import annotations

import re

_PATTERNS = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b(?:\d[ -]?){12,15}\d\b"), "[CARD]"),
    (re.compile(r"(?:\+?1[-.\s]?)?\(?\b\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b(?:this is|my name is|i am|i'm)\s+[A-Z][a-z]+\b", re.IGNORECASE), "[NAME_INTRO]"),
]


def redact(text: str) -> str:
    """Replace emails, phone numbers, SSNs, card numbers and self-introductions with tags."""
    if not isinstance(text, str):
        return ""
    for pattern, tag in _PATTERNS:
        text = pattern.sub(tag, text)
    return text
