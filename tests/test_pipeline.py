"""Checks on redaction, fallback naming and nearest-reason assignment."""

import numpy as np
import pandas as pd

from call_reasons import naming
from call_reasons.classify import assign
from call_reasons.redact import redact


def test_redact_removes_contact_details():
    text = "hi this is Sam, call me at 555-123-4567 or sam12@example.com, card 4111 1111 1111 1111"
    out = redact(text)
    assert "555-123-4567" not in out and "[PHONE]" in out
    assert "sam12@example.com" not in out and "[EMAIL]" in out
    assert "4111" not in out and "[CARD]" in out
    assert "Sam" not in out


def test_fallback_name_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    names = naming.name_clusters([{"terms": ["refill", "prescription", "early", "refill early"], "samples": ["refill please"]}])
    assert names[0]["named_by"] == "top_terms"
    assert names[0]["name"] == "Refill / Prescription / Early"


def test_assign_picks_most_similar_centroid():
    class Identity:
        def transform(self, x):
            return x

    class Vec:
        def transform(self, texts):
            return np.array([[1.0, 0.0] if "refill" in t else [0.0, 1.0] for t in texts])

    model = {"tfidf": Vec(), "svd": Identity(), "centroids": np.array([[1.0, 0.0], [0.0, 1.0]]), "leaf_ids": ["0.0", "1.0"]}
    leaves, sims = assign(pd.Series(["need a refill", "where is my box"]), model)
    assert leaves == ["0.0", "1.0"]
    assert np.allclose(sims, [1.0, 1.0])


def test_llm_name_is_parsed(monkeypatch):
    class Msg:
        content = [type("T", (), {"text": 'Sure: {"name": "Refill Requests", "description": "Callers want a refill."}'})()]

    class Client:
        class messages:
            @staticmethod
            def create(**kwargs):
                assert "[PHONE]" in kwargs["messages"][0]["content"]  # only redacted text is sent
                return Msg()

    monkeypatch.setattr(naming, "_client", lambda: Client())
    names = naming.name_clusters([{"terms": ["refill"], "samples": ["call me at [PHONE] about a refill"]}])
    assert names[0] == {"name": "Refill Requests", "description": "Callers want a refill.", "named_by": "claude-haiku-4-5"}
