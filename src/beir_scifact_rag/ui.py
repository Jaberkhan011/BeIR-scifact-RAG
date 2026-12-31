"""Streamlit workflow for dataset preparation and retrieval experiments."""

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from beir_scifact_rag.embedding import resolve_embedding_prefixes
from beir_scifact_rag.evaluation.selection import (
    HYBRID_MODE,
    RERANKER_MODE,
    RERANKER_QUERY_LIMIT,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "datasets"
INDEX_ROOT = PROJECT_ROOT / "artifacts/indexes"
EVALUATION_ROOT = PROJECT_ROOT / "evaluation_results/runs"
DATASETS = ("scifact", "fiqa", "nfcorpus")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def _run_command(
    command: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def _run_index_build(
    command: list[str],
    env: dict[str, str],
    progress: st.delta_generator.DeltaGenerator,
) -> tuple[subprocess.CompletedProcess[str], bool]:
    output = []
    cache_hit = False
    with subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as process:
        if process.stdout is not None:
            for line in process.stdout:
                if line.startswith("INDEX_PROGRESS\t"):
                    _, fraction, message = line.rstrip("\n").split("\t", 2)
                    progress.progress(float(fraction), text=message)
                elif line.strip() == "INDEX_CACHE_HIT":
                    cache_hit = True
                else:
                    output.append(line)
        returncode = process.wait()

    return (
        subprocess.CompletedProcess(
            command,
            returncode,
            stdout="".join(output),
            stderr="",
        ),
        cache_hit,
    )


def _index_directory(
    dataset: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
) -> Path:
    query_prefix, passage_prefix = resolve_embedding_prefixes(
        embedding_model,
        os.getenv("EMBEDDING_QUERY_PREFIX"),
        os.getenv("EMBEDDING_PASSAGE_PREFIX"),
    )
    config = {
        "index_schema_version": 3,
        "dataset": dataset,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embedding_model,
        "embedding_query_prefix": query_prefix,
        "embedding_passage_prefix": passage_prefix,
    }
    key = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return INDEX_ROOT / "by-config" / dataset / key


def _show_command_result(label: str, result: subprocess.CompletedProcess[str]) -> bool:
    if result.stdout.strip():
        st.code(result.stdout, language="text")
    if result.returncode:
        st.error(f"{label} failed (exit code {result.returncode}).")
        if result.stderr.strip():
            st.code(result.stderr, language="text")
        return False
    if result.stderr.strip():
        st.code(result.stderr, language="text")
    return True


def _run_dirs() -> list[Path]:
    if not EVALUATION_ROOT.exists():
        return []
    return sorted(
        (path for path in EVALUATION_ROOT.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )


def _load_comparison(run_dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata_rows = []
    metric_tables = []
    for run_dir in run_dirs:
        metadata_path = run_dir / "run_metadata.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        aggregate_path = run_dir / metadata["dataset"] / "aggregate.csv"
        if not aggregate_path.exists():
            continue
        metrics = pd.read_csv(aggregate_path, index_col=0)
        metrics.insert(0, "system", metrics.index)
        metrics.insert(0, "run_id", run_dir.name)
        metrics.insert(1, "dataset", metadata["dataset"])
        metric_tables.append(metrics.reset_index(drop=True))
        metadata_rows.append(metadata)

    comparison = (
        pd.concat(metric_tables, ignore_index=True) if metric_tables else pd.DataFrame()
    )
    metadata_frame = pd.DataFrame(metadata_rows)
    return comparison, metadata_frame


def _load_query_examples(
    run_dir: Path,
    dataset: str,
    system: str,
    evaluation_split: str = "test",
    query_limit: int = 5,
    result_limit: int = 5,
) -> pd.DataFrame:
    output_dir = run_dir / dataset
    runs = json.loads((output_dir / "runs.json").read_text(encoding="utf-8"))
    if system not in runs:
        return pd.DataFrame()

    questions = pd.read_parquet(DATA_ROOT / dataset / "questions.parquet")
    questions["_id"] = questions["_id"].astype(str)
    questions["query"] = (
        questions["title"].fillna("").astype(str).str.strip()
        + "\n"
        + questions["text"].fillna("").astype(str).str.strip()
    ).str.strip()
    query_by_id = dict(zip(questions["_id"], questions["query"]))

    if evaluation_split not in {"test", "train"}:
        raise ValueError(f"Unsupported evaluation split: {evaluation_split!r}")
    qrels = pd.read_parquet(DATA_ROOT / dataset / f"qrels_{evaluation_split}.parquet")
    relevant_by_query: dict[str, list[str]] = {}
    if "corpus-ids" in qrels.columns:
        for query_id, doc_ids in zip(qrels["query-id"], qrels["corpus-ids"]):
            if pd.isna(query_id):
                continue
            if pd.api.types.is_list_like(doc_ids) and not isinstance(
                doc_ids, (str, bytes)
            ):
                relevant_by_query[str(query_id)] = [
                    str(doc_id) for doc_id in doc_ids if not pd.isna(doc_id)
                ]
    else:
        for query_id, doc_id, score in zip(
            qrels["query-id"], qrels["corpus-id"], qrels["score"]
        ):
            if pd.isna(query_id) or pd.isna(doc_id) or pd.isna(score):
                continue
            if float(score) > 0:
                relevant_by_query.setdefault(str(query_id), []).append(str(doc_id))

    rows = []
    for query_id, ranked_docs in list(runs[system].items())[:query_limit]:
        query = query_by_id.get(str(query_id))
        if query is None:
            continue
        relevant_doc_ids = relevant_by_query.get(str(query_id), [])
        for doc_id in list(ranked_docs)[:result_limit]:
            rows.append(
                {
                    "query_id": str(query_id),
                    "query": query,
                    "retrieved_doc_id": str(doc_id),
                    "true_doc_ids (qrels)": ", ".join(relevant_doc_ids),
                }
            )
    return pd.DataFrame(rows)


st.set_page_config(page_title="BEIR retrieval experiments", layout="wide")
st.title("BEIR retrieval experiments")
st.caption(
    "Build BM25 over full documents and dense embeddings over recursive text "
    "chunks, then compare reproducible evaluation runs."
)

with st.sidebar:
    st.header("Experiment configuration")
    dataset = st.selectbox("Dataset", DATASETS)
    evaluation_split = st.selectbox("Evaluation split", ("test", "train"))
    chunk_size = st.number_input(
        "Dense chunk size (characters)",
        min_value=1,
        value=800,
        step=100,
    )
    chunk_overlap = st.number_input(
        "Dense chunk overlap (characters)",
        min_value=0,
        max_value=int(chunk_size) - 1,
        value=min(200, int(chunk_size) - 1),
        step=25,
    )
    embedding_model = st.text_input("Embedding model", value=DEFAULT_EMBEDDING_MODEL)
    reranker_model = st.text_input("Reranker model", value=DEFAULT_RERANKER_MODEL)
    candidate_k = st.number_input(
        "Retrieval candidates per retriever",
        min_value=1,
        value=50,
        step=10,
    )
    rerank_candidate_k = st.number_input(
        "Candidates sent to reranker",
        min_value=1,
        value=10,
        step=10,
    )
    rrf_k = st.number_input(
        "RRF K",
        min_value=1,
        value=60,
        step=10,
    )
    bm25_rrf_weight = st.number_input(
        "BM25 RRF weight",
        min_value=0.0,
        value=0.5,
        step=0.1,
    )
    dense_rrf_weight = st.number_input(
        "Dense RRF weight",
        min_value=0.0,
        value=0.5,
        step=0.1,
    )
    valid_rrf_weights = bm25_rrf_weight + dense_rrf_weight > 0
    if not valid_rrf_weights:
        st.warning("At least one RRF weight must be greater than zero.")

dataset_dir = DATA_ROOT / dataset
dataset_ready = all(
    (dataset_dir / f"{name}.parquet").exists()
    for name in ("corpus", "questions", "qrels_train", "qrels_test")
)

download_col, run_col = st.columns(2)
with download_col:
    st.subheader("1. Dataset")
    if dataset_ready:
        st.success(f"{dataset} is downloaded at `{dataset_dir}`.")
    else:
        st.info(f"{dataset} is not downloaded yet.")
    if st.button("Download dataset", disabled=dataset_ready, use_container_width=True):
        result = _run_command(
            [
                sys.executable,
                "-m",
                "beir_scifact_rag.download_datasets.download",
                "--datasets",
                dataset,
                "--output-root",
                str(DATA_ROOT),
            ],
            os.environ.copy(),
        )
        if _show_command_result("Dataset download", result):
            st.success(f"Downloaded {dataset}. Refreshing status...")
            st.rerun()

with run_col:
    st.subheader("2. Build and evaluate")
    st.write(
        "Each experiment stores its index, metrics, ranked results, and configuration separately."
    )
    st.caption(
        "Hybrid evaluates all eligible queries. The reranker option evaluates "
        "the same baselines plus reranking on the first 50 queries."
    )
    run_hybrid = st.button(
        "1. Hybrid retrieval (BM25 + Dense + RRF) — all queries",
        disabled=not dataset_ready or not valid_rrf_weights,
        type="primary",
        use_container_width=True,
    )
    run_with_reranker = st.button(
        "2. Hybrid + reranker — 50 queries",
        disabled=not dataset_ready or not valid_rrf_weights,
        use_container_width=True,
    )
    if run_hybrid or run_with_reranker:
        evaluation_mode = RERANKER_MODE if run_with_reranker else HYBRID_MODE
        timestamp = datetime.now().astimezone()
        run_id = f"{timestamp:%Y%m%d-%H%M%S}_{dataset}_{uuid4().hex[:8]}"
        run_dir = EVALUATION_ROOT / run_id
        index_dir = _index_directory(
            dataset,
            int(chunk_size),
            int(chunk_overlap),
            embedding_model.strip(),
        )
        run_dir.mkdir(parents=True, exist_ok=False)

        env = os.environ.copy()
        env.update(
            {
                "DATASET_NAME": dataset,
                "DATA_ROOT": str(DATA_ROOT),
                "DB_ROOT": str(INDEX_ROOT),
                "DB_DIR": str(index_dir),
                "CHUNK_SIZE": str(int(chunk_size)),
                "CHUNK_OVERLAP": str(int(chunk_overlap)),
                "EMBEDDING_MODEL": embedding_model.strip(),
                "RERANKER_MODEL": reranker_model.strip(),
                "CANDIDATE_K": str(int(candidate_k)),
                "RERANK_CANDIDATE_K": str(int(rerank_candidate_k)),
                "RRF_K": str(int(rrf_k)),
                "BM25_RRF_WEIGHT": str(float(bm25_rrf_weight)),
                "DENSE_RRF_WEIGHT": str(float(dense_rrf_weight)),
                "EVALUATION_MODE": evaluation_mode,
                "EVALUATION_SPLIT": evaluation_split,
                "EVALUATION_ROOT": str(run_dir),
            }
        )
        metadata = {
            "run_id": run_id,
            "created_at": timestamp.isoformat(),
            "dataset": dataset,
            "evaluation_mode": evaluation_mode,
            "evaluation_split": evaluation_split,
            "dense_chunk_size": int(chunk_size),
            "dense_chunk_overlap": int(chunk_overlap),
            "embedding_model": embedding_model.strip(),
            "reranker_model": reranker_model.strip(),
            "candidate_k": int(candidate_k),
            "retrieval_candidate_k": int(candidate_k),
            "rerank_candidate_k": int(rerank_candidate_k),
            "rrf_k": int(rrf_k),
            "bm25_rrf_weight": float(bm25_rrf_weight),
            "dense_rrf_weight": float(dense_rrf_weight),
            "reranker_query_limit": (
                RERANKER_QUERY_LIMIT if evaluation_mode == RERANKER_MODE else None
            ),
            "index_path": str(index_dir),
            "index_cache_key": str(index_dir.relative_to(INDEX_ROOT)),
            "index_cache_hit": False,
            "results_path": str(run_dir / dataset),
            "status": "running",
        }
        metadata_path = run_dir / "run_metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )

        with st.status("Building index and evaluating...", expanded=True) as status:
            st.write("Building BM25 and dense indexes...")
            index_progress = st.progress(0, text="Preparing index")
            build_result, cache_hit = _run_index_build(
                [sys.executable, "-m", "beir_scifact_rag.indexing.build"],
                env,
                index_progress,
            )
            metadata["index_cache_hit"] = cache_hit
            if not _show_command_result("Index build", build_result):
                metadata["status"] = "failed"
                metadata["failure_stage"] = "index_build"
                status.update(label="Index build failed", state="error")
            else:
                index_progress.progress(1.0, text="Index ready")
                if cache_hit:
                    st.success("Reused an existing index with the same configuration.")
                else:
                    st.success("Built and cached a new index.")
                metadata["index_config"] = json.loads(
                    (index_dir / "config.json").read_text(encoding="utf-8")
                )
                metadata["embedding_query_prefix"] = metadata["index_config"][
                    "embedding_query_prefix"
                ]
                metadata["embedding_passage_prefix"] = metadata["index_config"][
                    "embedding_passage_prefix"
                ]
                st.write("Running evaluation...")
                eval_result = _run_command(
                    [sys.executable, "-m", "beir_scifact_rag.evaluation.run"],
                    env,
                )
                if _show_command_result("Evaluation", eval_result):
                    metadata["evaluation_config"] = json.loads(
                        (run_dir / dataset / "config.json").read_text(encoding="utf-8")
                    )
                    metadata["status"] = "completed"
                    status.update(label="Experiment completed", state="complete")
                    st.success(f"Saved run `{run_id}`.")
                else:
                    metadata["status"] = "failed"
                    metadata["failure_stage"] = "evaluation"
                    status.update(label="Evaluation failed", state="error")
            metadata_path.write_text(
                json.dumps(metadata, indent=2) + "\n",
                encoding="utf-8",
            )

st.divider()
st.header("Compare saved runs")
run_dirs = _run_dirs()
if run_dirs:
    comparison, metadata_frame = _load_comparison(run_dirs)
    if not metadata_frame.empty:
        st.subheader("Experiment settings")
        st.dataframe(
            metadata_frame.sort_values("created_at", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
    if not comparison.empty:
        st.subheader("Evaluation metrics")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.download_button(
            "Download comparison CSV",
            comparison.to_csv(index=False).encode("utf-8"),
            file_name="beir_experiment_comparison.csv",
            mime="text/csv",
        )
    else:
        st.info("No completed runs with saved metadata were found.")
else:
    st.info("Completed experiment runs will appear here.")

completed_runs = []
for candidate in run_dirs:
    metadata_path = candidate / "run_metadata.json"
    if metadata_path.exists():
        candidate_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            candidate_metadata.get("status") == "completed"
            and (candidate / candidate_metadata["dataset"] / "runs.json").exists()
        ):
            completed_runs.append((candidate, candidate_metadata))

if completed_runs:
    st.divider()
    st.header("Example query retrievals")
    selected_run, selected_metadata = st.selectbox(
        "Experiment run",
        completed_runs,
        format_func=lambda item: f"{item[0].name} ({item[1]['dataset']})",
        key="example_query_run",
    )
    result_path = selected_run / selected_metadata["dataset"] / "runs.json"
    saved_runs = json.loads(result_path.read_text(encoding="utf-8"))
    system = st.selectbox(
        "Retrieval system",
        list(saved_runs),
        index=(
            list(saved_runs).index("Hybrid + Reranker")
            if "Hybrid + Reranker" in saved_runs
            else 0
        ),
        key="example_query_system",
    )
    examples = _load_query_examples(
        selected_run,
        selected_metadata["dataset"],
        system,
        evaluation_split=selected_metadata.get("evaluation_split", "test"),
    )
    if examples.empty:
        st.info("No query results are available for this selection.")
    else:
        st.caption(
            "First five evaluated queries; showing each query’s top five retrieved document IDs."
        )
        st.dataframe(examples, use_container_width=True, hide_index=True)
