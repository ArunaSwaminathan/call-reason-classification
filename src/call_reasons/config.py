"""Configuration for call-reason classification."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_DIR / "data" / "transcripts.csv"

ARTIFACT_DIR = PROJECT_DIR / "artifacts"
BUCKETS_DIR = ARTIFACT_DIR / "buckets"  # one folder per bucketing run, plus "latest"
WAREHOUSE_PATH = ARTIFACT_DIR / "call_reasons.duckdb"

# Text representation
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)
SVD_COMPONENTS = 20

# Hierarchy: parent clusters, then sub-clusters inside each parent.
# The number at each level is chosen by silhouette score within these ranges.
PARENT_K_RANGE = range(8, 13)
CHILD_K_RANGE = range(2, 6)
MIN_PARENT_SIZE_FOR_CHILDREN = 150
# A parent is split only when its sub-clusters are clearly separated.
MIN_CHILD_SILHOUETTE = 0.30
SILHOUETTE_SAMPLE = 3000
RANDOM_STATE = 42

# Weekly bucketing uses this many days of history.
BUCKET_WINDOW_DAYS = 90

# Cluster naming. Claude names clusters when ANTHROPIC_API_KEY is set;
# otherwise names come from the top terms. Only redacted text is sent.
LLM_MODEL = "claude-haiku-4-5"
LLM_SAMPLES_PER_CLUSTER = 12
LLM_MAX_CHARS_PER_SAMPLE = 400

ASSIGNMENTS_TABLE = "call_reason_assignments"
DAILY_TRENDS_TABLE = "call_reason_daily"
