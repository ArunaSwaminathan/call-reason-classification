"""Daily job: assign each new transcript to its nearest reason and update daily trends.

Uses the latest bucket set, so reasons stay stable between weekly rebuilds. Writes one row
per call and a daily count per reason, with a flag when a reason's share jumps well above
its recent norm.

Usage: python -m call_reasons.classify [--date 2026-11-29]
"""

from __future__ import annotations

import argparse
import json
import pickle

import duckdb
import numpy as np
import pandas as pd

from call_reasons import config
from call_reasons.redact import redact

TREND_WINDOW_DAYS = 28
SPIKE_Z = 3.0
MIN_SPIKE_CALLS = 10  # ignore jumps on tiny counts


def load_buckets(version: str = "latest"):
    folder = config.BUCKETS_DIR / version
    with open(folder / "model.pkl", "rb") as f:
        model = pickle.load(f)
    reasons = pd.read_csv(folder / "reasons.csv", dtype={"leaf_id": str})
    meta = json.loads((folder / "metadata.json").read_text())
    return model, reasons, meta


def assign(texts: pd.Series, model) -> tuple[list[str], np.ndarray]:
    X = model["svd"].transform(model["tfidf"].transform(texts.map(redact)))
    sims = X @ model["centroids"].T  # rows and centroids are unit-normalized: cosine similarity
    best = sims.argmax(axis=1)
    return [model["leaf_ids"][i] for i in best], sims.max(axis=1)


def run(day: str) -> pd.DataFrame:
    model, reasons, meta = load_buckets()
    df = pd.read_csv(config.SOURCE_PATH, parse_dates=["call_date"])
    todays = df[df.call_date == pd.Timestamp(day)].copy()
    if todays.empty:
        print(f"No transcripts on {day}")
        return todays
    leaf, score = assign(todays.transcript, model)
    todays["leaf_id"] = leaf
    todays["similarity"] = score.round(4)
    todays = todays.merge(reasons[["leaf_id", "parent_name", "reason_name"]], on="leaf_id", how="left")
    todays["bucket_version"] = meta["version"]
    out = todays[["call_id", "call_date", "source", "leaf_id", "parent_name", "reason_name", "similarity", "bucket_version"]]

    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config.WAREHOUSE_PATH.as_posix())
    con.register("_out", out)
    con.execute(f"CREATE TABLE IF NOT EXISTS {config.ASSIGNMENTS_TABLE} AS SELECT * FROM _out WHERE FALSE")
    con.execute(f"DELETE FROM {config.ASSIGNMENTS_TABLE} WHERE call_date = ?", [pd.Timestamp(day)])
    con.execute(f"INSERT INTO {config.ASSIGNMENTS_TABLE} SELECT * FROM _out")
    # Trends at the parent level: stable enough to watch daily. Leaf counts stay in the assignments table.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {config.DAILY_TRENDS_TABLE} AS
        WITH daily AS (
            SELECT call_date, parent_name, COUNT(*) AS calls
            FROM {config.ASSIGNMENTS_TABLE} GROUP BY ALL
        ),
        shares AS (
            SELECT *, calls / SUM(calls) OVER (PARTITION BY call_date) AS share FROM daily
        ),
        stats AS (
            SELECT *,
                AVG(share) OVER w AS share_mean_prior,
                STDDEV_SAMP(share) OVER w AS share_std_prior
            FROM shares
            WINDOW w AS (PARTITION BY parent_name ORDER BY call_date
                         RANGE BETWEEN INTERVAL {TREND_WINDOW_DAYS} DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING)
        )
        SELECT *,
            (share - share_mean_prior) / NULLIF(share_std_prior, 0) AS share_z,
            COALESCE(calls >= {MIN_SPIKE_CALLS}
                     AND (share - share_mean_prior) / NULLIF(share_std_prior, 0) > {SPIKE_Z}, FALSE) AS is_spike
        FROM stats
        """
    )
    spikes = con.execute(
        f"SELECT parent_name, calls, share, ROUND(share_z, 1) FROM {config.DAILY_TRENDS_TABLE} "
        "WHERE call_date = ? AND is_spike ORDER BY share_z DESC",
        [pd.Timestamp(day)],
    ).fetchall()
    con.close()

    print(f"Classified {len(out):,} transcripts on {day} with {meta['version']}")
    print(out.reason_name.value_counts().head(5).to_string())
    for name, calls, share, z in spikes:
        print(f"  SPIKE: {name} at {share:.1%} of calls ({calls}), z={z}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-11-29")
    parser.add_argument("--backfill-days", type=int, default=0, help="Also classify the N days before --date.")
    args = parser.parse_args()
    days = pd.date_range(end=pd.Timestamp(args.date), periods=args.backfill_days + 1, freq="D")
    for d in days:
        run(d.date().isoformat())


if __name__ == "__main__":
    main()
