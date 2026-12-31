import math
import os
from pathlib import Path

from dotenv import load_dotenv

from beir_scifact_rag.embedding import resolve_embedding_prefixes

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_project_path(raw_value, default: Path) -> Path:
    """Resolve project-local relative paths against the repository root."""

    if raw_value is None:
        return default

    value = str(raw_value).strip()
    if not value:
        return default

    path = Path(value)
    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


DATASET_NAME = os.getenv("DATASET_NAME", "scifact").lower()
DATA_ROOT = _resolve_project_path(os.getenv("DATA_ROOT"), PROJECT_ROOT / "datasets")
DB_ROOT = _resolve_project_path(
    os.getenv("DB_ROOT"),
    PROJECT_ROOT / "artifacts/indexes",
)

DATASET_DIR = DATA_ROOT / DATASET_NAME
LEGACY_DATASET_DIR = DATA_ROOT
if (
    DATASET_NAME == "scifact"
    and not DATASET_DIR.exists()
    and (LEGACY_DATASET_DIR / "corpus.parquet").exists()
):
    DATASET_DIR = LEGACY_DATASET_DIR

CORPUS_PATH = _resolve_project_path(
    os.getenv("CORPUS_PATH"),
    DATASET_DIR / "corpus.parquet",
)
QUESTIONS_PATH = _resolve_project_path(
    os.getenv("QUESTIONS_PATH"),
    DATASET_DIR / "questions.parquet",
)
QRELS_PATH = _resolve_project_path(
    os.getenv("QRELS_PATH"),
    DATASET_DIR / "qrels_test.parquet",
)

SCOPED_DB_DIR = DB_ROOT / DATASET_NAME
if (
    DATASET_NAME == "scifact"
    and not SCOPED_DB_DIR.exists()
    and (DB_ROOT / "config.json").exists()
):
    SCOPED_DB_DIR = DB_ROOT
DB_DIR = _resolve_project_path(os.getenv("DB_DIR"), SCOPED_DB_DIR)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than zero.")
if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE.")

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

EMBEDDING_QUERY_PREFIX, EMBEDDING_PASSAGE_PREFIX = resolve_embedding_prefixes(
    EMBEDDING_MODEL_NAME,
    os.getenv("EMBEDDING_QUERY_PREFIX"),
    os.getenv("EMBEDDING_PASSAGE_PREFIX"),
)
BM25_K1 = 1.2
BM25_B = 0.75

RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
)

EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "64"))
RERANKER_MAX_LENGTH = int(os.getenv("RERANKER_MAX_LENGTH", "512"))

if EMBEDDING_BATCH_SIZE <= 0:
    raise ValueError("EMBEDDING_BATCH_SIZE must be greater than zero.")
if RERANKER_BATCH_SIZE <= 0 or RERANKER_MAX_LENGTH <= 0:
    raise ValueError("Reranker batch size and max length must be greater than zero.")

# ==========================================
# Retrieval Configuration
# ==========================================

# Number of final documents returned to the user.
# This is the final retrieval depth, not the evaluation depth.
TOP_K = int(os.getenv("TOP_K", "10"))

# Number of top-ranked documents considered when calculating
# retrieval evaluation metrics such as Recall@K and NDCG@K.
# Default: 50, configurable through environment variables.
EVALUATION_K = int(os.getenv("EVALUATION_K", "50"))

# Number of candidates retrieved by the individual retrieval
# methods (BM25 and Dense) before rank fusion.
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "50"))

# Number of candidates passed to the reranking stage.
# This parameter controls reranker input depth when reranking
# is enabled. It does not mean reranking is currently active.
RERANK_CANDIDATE_K = int(os.getenv("RERANK_CANDIDATE_K", "10"))

# Evaluation depth must cover at least the final retrieval depth.
if TOP_K <= 0:
    raise ValueError("TOP_K must be greater than zero.")
if EVALUATION_K < TOP_K:
    raise ValueError("EVALUATION_K must be at least TOP_K.")

# Candidate depths must be positive integers.
if CANDIDATE_K <= 0 or RERANK_CANDIDATE_K <= 0:
    raise ValueError("Candidate depths must be greater than zero.")


# ==========================================
# Reciprocal Rank Fusion (RRF)
# ==========================================

# RRF smoothing constant.
# A higher value reduces the impact of differences
# between individual retrieval ranks.
# Default value: 60.
RRF_K = int(os.getenv("RRF_K", "60"))

if RRF_K < 0:
    raise ValueError("RRF_K must be non-negative.")


# ==========================================
# Retrieval Method Weights
# ==========================================

# Contribution of BM25 (keyword-based retrieval)
# to the final Reciprocal Rank Fusion score.
BM25_RRF_WEIGHT = float(os.getenv("BM25_RRF_WEIGHT", "0.5"))

# Contribution of Dense Retrieval (semantic search)
# to the final Reciprocal Rank Fusion score.
DENSE_RRF_WEIGHT = float(os.getenv("DENSE_RRF_WEIGHT", "0.5"))

# Validate weights:
# 1. Both weights must be finite numbers.
# 2. Neither weight can be negative.
# 3. At least one retrieval method must have a non-zero weight.
if (
    not math.isfinite(BM25_RRF_WEIGHT)
    or not math.isfinite(DENSE_RRF_WEIGHT)
    or BM25_RRF_WEIGHT < 0
    or DENSE_RRF_WEIGHT < 0
    or BM25_RRF_WEIGHT + DENSE_RRF_WEIGHT == 0
):
    raise ValueError("RRF weights must be finite, non-negative, and not both zero.")
