# Call-reason classification

Groups every customer-care call and voicemail transcript into **reasons people call**. **Claude** gives each reason a plain-language name, and the project tracks the daily mix so care leaders see emerging issues early.

The whole project runs locally on synthetic transcripts. With an `ANTHROPIC_API_KEY`, clusters get names written by Claude. Without one, they're named from their top terms, and the rest of the pipeline works the same.

## The decision it supports

> Care leadership reviews call trends every morning. If "Where is my order" calls jump from 12% to 20% of volume, they alert the shipping team and adjust staffing before the queue builds, instead of finding out from weekly reports.

## How it works

```
transcripts ──▶ redact PII ──▶ TF-IDF + SVD ──▶ parent k-means (k by silhouette)
                                                   └─▶ sub-clusters per large parent (k by silhouette)
                                                            └─▶ Claude names each cluster (redacted samples only)
weekly:  bucket.py   saves a versioned bucket set   (vectorizer, centroids, reason names)
daily:   classify.py assigns each new call to its nearest reason → daily trends + spike flags
```

| Step | What it does | Why |
| --- | --- | --- |
| **Redaction first** | Emails, phone numbers, SSNs, card numbers and self-introductions become tags before any modeling | No personal details reach the vectorizer, the saved model or the LLM |
| **Two-level hierarchy** | Parent reasons (8–12) and, where the separation is clear, sub-reasons (2–5 per parent) | Leaders see the big picture, and analysts can drill in |
| **k chosen by silhouette** | Each level tries a range of k and keeps the best-separated solution, skipping solutions with tiny fragments | No hand-picked cluster counts |
| **Claude names the clusters** | Claude reads 12 redacted samples plus the top terms and returns a name and a one-line description, avoiding the names of sibling clusters | Labels people can act on, such as "Tracking Not Updating" instead of "number / updated / days" |
| **Weekly rebuild, daily classification** | Rebuilding reasons changes them, so it runs weekly. Daily runs only assign calls to the saved reasons | Trends stay comparable from day to day |
| **Spike flags** | A parent reason's daily share is compared with its prior 28 days. A day is flagged above z = 3, with at least 10 calls | Catches real surges without alerting on tiny counts |

## Run it

```bash
pip install -e ".[dev]"                  # add ",llm" for Claude naming
export ANTHROPIC_API_KEY=...             # optional

python scripts/generate_synthetic_transcripts.py      # ~6,000 calls over 120 days
pytest
python -m call_reasons.bucket --as-of 2026-11-30      # weekly: build and name reasons
python -m call_reasons.classify --date 2026-11-29 --backfill-days 34   # daily: classify and trend
```

Example output on the synthetic data (top-term names, no API key):

```
Parent clusters: k=12 (silhouette 0.429) on 4,439 transcripts
Saved buckets_20261130: 45 reasons under 12 parents
  Adjusted Rand vs planted reasons: 0.590
...
  SPIKE: Order / Placed / Processing at 23.3% of calls (14), z=3.1
```

The synthetic data plants a shipping problem in the last three weeks, and the spike flags pick it up.

## Outputs

All outputs go to `artifacts/`, which git ignores.

| Output | Written by | Contents |
| --- | --- | --- |
| `buckets/<version>/` and `buckets/latest/` | bucket | Vectorizer and centroids (`model.pkl`), `reasons.csv` with names and descriptions, `metadata.json` |
| `call_reasons.duckdb` → `call_reason_assignments` | classify | One row per call: reason, parent, similarity, bucket version |
| `call_reasons.duckdb` → `call_reason_daily` | classify | Daily calls and share per parent reason, prior mean and standard deviation, z-score, spike flag |

## Evaluating it honestly

- Clustering has no single accuracy number. This project reports **silhouette** for separation and, on synthetic data only, the **Adjusted Rand Index** against the planted reasons.
- With real calls, the success measures to add are agreement with a small hand-labeled sample, how often care leads rename a cluster, and whether flagged spikes match the incidents leaders actually see.
- TF-IDF is a deliberately simple, transparent baseline. Swapping in sentence embeddings, from a hosted embedding API or a local model, would separate paraphrases better. Only `bucket.build_vectorizer` and `classify.assign` would change.

## Governance notes

- Only redacted text goes to the LLM, and the prompt asks for names with no personal details.
- The vectorizer is fit on redacted text, so the saved model holds no personal data.
- Every assignment records the bucket version it used, so you can trace why a call landed where it did.
- Reasons are rebuilt on a fixed schedule rather than on demand, and old bucket sets are kept for comparison.

## Data

`scripts/generate_synthetic_transcripts.py` builds fictional calls from phrases for ten reasons. It mixes in greetings, filler, small talk and fake contact details. No real transcripts are included.
