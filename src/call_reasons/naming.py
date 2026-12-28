"""Give each cluster a short, human-readable name.

With ANTHROPIC_API_KEY set, Claude reads a sample of redacted transcripts and the top
terms for each cluster and returns a name and a one-line description. Without a key,
or if a call fails, the name falls back to the cluster's top terms, so the pipeline
always runs.
"""

from __future__ import annotations

import json
import os

from call_reasons import config

PROMPT = """You are labeling clusters of customer-care call transcripts for a care-team dashboard.

Top terms for this cluster: {terms}

Sample transcripts (personal details already removed):
{samples}

Sibling clusters already named: {siblings}

Reply with JSON only: {{"name": "<2-5 word reason, Title Case>", "description": "<one sentence on what callers want>"}}
The name must describe why the customer called, be distinct from the sibling names, and contain no personal details."""


def fallback_name(terms: list[str]) -> dict:
    words = [t for t in terms if " " not in t][:3] or terms[:3]
    return {"name": " / ".join(w.title() for w in words), "description": "Named from top terms (no LLM).", "named_by": "top_terms"}


def _client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic()


def name_clusters(clusters: list[dict]) -> list[dict]:
    """``clusters``: dicts with ``terms`` (list[str]) and ``samples`` (list[str], already redacted)."""
    client = _client()
    named: list[dict] = []
    for c in clusters:
        result = fallback_name(c["terms"])
        if client is not None:
            samples = "\n".join(f"- {s[: config.LLM_MAX_CHARS_PER_SAMPLE]}" for s in c["samples"][: config.LLM_SAMPLES_PER_CLUSTER])
            prompt = PROMPT.format(
                terms=", ".join(c["terms"][:15]),
                samples=samples,
                siblings=", ".join(n["name"] for n in named) or "none",
            )
            try:
                msg = client.messages.create(
                    model=config.LLM_MODEL,
                    max_tokens=200,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = msg.content[0].text.strip()
                start, end = text.find("{"), text.rfind("}")
                parsed = json.loads(text[start : end + 1])
                if parsed.get("name"):
                    result = {
                        "name": str(parsed["name"])[:60],
                        "description": str(parsed.get("description", ""))[:240],
                        "named_by": config.LLM_MODEL,
                    }
            except Exception as exc:  # network, quota or parsing problems fall back to terms
                print(f"  naming fell back to top terms: {type(exc).__name__}")
        named.append(result)
    return named
