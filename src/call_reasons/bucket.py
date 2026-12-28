"""Weekly job: build the call-reason hierarchy.

Redacts and vectorizes recent transcripts, picks the number of parent clusters by
silhouette score, splits each large parent into sub-clusters the same way, names every
cluster, and saves a versioned bucket set. Re-running it resets the reasons, so it runs
weekly while classification runs daily.

Usage: python -m call_reasons.bucket [--as-of 2026-11-30]
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from call_reasons import config, naming
from call_reasons.redact import redact

# Conversation filler and redaction tags carry no information about why someone called.
STOP_EXTRA = [
    "hi", "hello", "hey", "thanks", "thank", "okay", "um", "yes", "bye", "great", "sorry", "good",
    "morning", "picking", "appreciate", "help", "works", "guess", "basically", "know", "let", "really",
    "reach", "name_intro", "phone", "email", "card", "ssn",
    # small talk that shows up in calls of every kind
    "dog", "cat", "weather", "terrible", "lately", "doing", "better", "customer", "years", "tried", "website",
]


def build_vectorizer():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    tfidf = TfidfVectorizer(
        max_features=config.MAX_FEATURES,
        ngram_range=config.NGRAM_RANGE,
        stop_words=list(ENGLISH_STOP_WORDS.union(STOP_EXTRA)),
        sublinear_tf=True,
        min_df=3,
    )
    return tfidf


def choose_k(X: np.ndarray, k_range, seed: int, min_size: int = 1) -> tuple[int, KMeans, float]:
    """Fit k-means for each k and keep the one with the best silhouette score.

    Solutions with a cluster smaller than ``min_size`` are skipped, so tiny fragments
    don't become reasons of their own.
    """
    best = (None, None, -1.0)
    n = len(X)
    sample = min(config.SILHOUETTE_SAMPLE, n)
    for k in k_range:
        if k >= n:
            break
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X)
        if np.bincount(km.labels_).min() < min_size:
            continue
        score = silhouette_score(X, km.labels_, sample_size=sample, random_state=seed)
        if score > best[2]:
            best = (k, km, float(score))
    return best


def top_terms(tfidf_matrix, labels: np.ndarray, label: int, vocab: np.ndarray, n: int = 15) -> list[str]:
    rows = tfidf_matrix[labels == label]
    weights = np.asarray(rows.mean(axis=0)).ravel()
    return list(vocab[np.argsort(weights)[::-1][:n]])


def run(as_of: str) -> dict:
    df = pd.read_csv(config.SOURCE_PATH, parse_dates=["call_date"])
    end = pd.Timestamp(as_of)
    window = df[(df.call_date < end) & (df.call_date >= end - timedelta(days=config.BUCKET_WINDOW_DAYS))].copy()
    window["clean"] = window.transcript.map(redact)

    tfidf = build_vectorizer()
    T = tfidf.fit_transform(window.clean)
    svd = make_pipeline(TruncatedSVD(config.SVD_COMPONENTS, random_state=config.RANDOM_STATE), Normalizer(copy=False))
    X = svd.fit_transform(T)
    vocab = np.array(tfidf.get_feature_names_out())

    k, parent_km, parent_score = choose_k(X, config.PARENT_K_RANGE, config.RANDOM_STATE)
    parents = parent_km.labels_
    print(f"Parent clusters: k={k} (silhouette {parent_score:.3f}) on {len(window):,} transcripts")

    leaves = []  # each leaf: parent id, child id, centroid
    leaf_labels = np.empty(len(window), dtype=object)
    parent_info = []
    for p in range(k):
        mask = parents == p
        Xp = X[mask]
        children = None
        if mask.sum() >= config.MIN_PARENT_SIZE_FOR_CHILDREN:
            ck, child_km, child_score = choose_k(Xp, config.CHILD_K_RANGE, config.RANDOM_STATE, min_size=max(30, int(0.1 * len(Xp))))
            if child_km is not None and child_score >= config.MIN_CHILD_SILHOUETTE:
                children = child_km
        parent_info.append({"parent": p, "terms": top_terms(T, parents, p, vocab), "samples": list(window.clean[mask].head(config.LLM_SAMPLES_PER_CLUSTER))})
        if children is None:
            leaves.append({"parent": p, "child": 0, "centroid": parent_km.cluster_centers_[p]})
            leaf_labels[mask] = f"{p}.0"
        else:
            idx = np.where(mask)[0]
            for c in range(children.n_clusters):
                leaves.append({"parent": p, "child": c, "centroid": children.cluster_centers_[c]})
                leaf_labels[idx[children.labels_ == c]] = f"{p}.{c}"

    # Name parents, then children within each parent
    parent_names = naming.name_clusters(parent_info)
    leaf_meta = []
    for p in range(k):
        kids = [l for l in leaves if l["parent"] == p]
        if len(kids) == 1:
            child_names = [{"name": parent_names[p]["name"], "description": parent_names[p]["description"], "named_by": parent_names[p]["named_by"]}]
        else:
            child_inputs = []
            for l in kids:
                m = leaf_labels == f"{p}.{l['child']}"
                child_inputs.append(
                    {
                        "terms": top_terms(T, m.astype(int), 1, vocab),
                        "samples": list(window.clean[m].head(config.LLM_SAMPLES_PER_CLUSTER)),
                    }
                )
            child_names = naming.name_clusters(child_inputs)
        for l, n in zip(kids, child_names):
            leaf_meta.append(
                {
                    "leaf_id": f"{p}.{l['child']}",
                    "parent_id": p,
                    "parent_name": parent_names[p]["name"],
                    "reason_name": n["name"],
                    "description": n["description"],
                    "named_by": n["named_by"],
                    "size": int((leaf_labels == f"{p}.{l['child']}").sum()),
                }
            )

    version = f"buckets_{date.fromisoformat(as_of):%Y%m%d}"
    meta = {
        "version": version,
        "as_of": as_of,
        "transcripts": len(window),
        "parent_k": k,
        "parent_silhouette": parent_score,
        "leaves": len(leaves),
    }
    if "true_reason" in window:  # synthetic data only: how well clusters recover the planted reasons
        meta["adjusted_rand_vs_true_reason"] = float(adjusted_rand_score(window.true_reason, parents))

    target = config.BUCKETS_DIR / version
    target.mkdir(parents=True, exist_ok=True)
    with open(target / "model.pkl", "wb") as f:
        pickle.dump(
            {"tfidf": tfidf, "svd": svd, "centroids": np.vstack([l["centroid"] for l in leaves]), "leaf_ids": [f"{l['parent']}.{l['child']}" for l in leaves]},
            f,
        )
    pd.DataFrame(leaf_meta).to_csv(target / "reasons.csv", index=False)
    (target / "metadata.json").write_text(json.dumps(meta, indent=2))
    latest = config.BUCKETS_DIR / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(target, latest)

    print(f"Saved {version}: {len(leaves)} reasons under {k} parents")
    if "adjusted_rand_vs_true_reason" in meta:
        print(f"  Adjusted Rand vs planted reasons: {meta['adjusted_rand_vs_true_reason']:.3f}")
    print(pd.DataFrame(leaf_meta)[["leaf_id", "parent_name", "reason_name", "size", "named_by"]].to_string(index=False))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default="2026-11-30")
    run(parser.parse_args().as_of)


if __name__ == "__main__":
    main()
