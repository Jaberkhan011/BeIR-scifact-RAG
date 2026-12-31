# BeIR SciFact RAG

An end-to-end hybrid retrieval benchmark for the **SciFact** dataset. The
pipeline combines BM25 over full title-and-abstract documents, normalized
SentenceTransformers embeddings of recursive text chunks, reciprocal-rank
fusion, and local cross-encoder reranking. It evaluates retrieval and does not
generate answers.

The repository contains the source code and published SciFact evaluation
outputs. Downloaded datasets, generated indexes, and model caches stay local
and are ignored by Git.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- Enough disk space for the SciFact data and locally cached models

## Setup

```bash
uv sync
cp .env.example .env
```

The defaults use `datasets/scifact/` for data and
`artifacts/indexes/scifact/` for the generated index. Edit
`.env` only when you need different paths or model settings. Never commit
`.env` or real API keys.

## Download SciFact

```bash
uv run python -m beir_scifact_rag.download_datasets.download --datasets scifact
```

This writes `corpus.parquet`, `questions.parquet`, `qrels_train.parquet`, and
`qrels_test.parquet` to `datasets/scifact/`; each qrels file contains only
positive relevance judgments from its named split, with each query's relevant
document IDs stored as a `corpus-ids` list.

## Build the retrieval index

```bash
uv run python -m beir_scifact_rag.indexing.build
```

The index contains one rank_bm25 entry per complete document and one Chroma
vector per recursive text chunk. BM25 searches the complete title and
abstract; dense chunk hits are reduced to each document's best-matching chunk.
Hybrid retrieval first reduces dense chunk hits to one ranked result per
document, then combines the BM25 and dense document rankings with weighted
reciprocal-rank fusion. Dense chunk size and overlap default to 800 and 200
characters. BM25 uses lowercase Unicode word tokenization with `k1=1.2` and
`b=0.75`. Dense embeddings use the model's native dimension. E5 query/passage
prefixes and the BGE query instruction are inferred from the model name;
`EMBEDDING_QUERY_PREFIX` and
`EMBEDDING_PASSAGE_PREFIX` can override them.
Legacy FAISS and bm25s indexes are incompatible and are rebuilt on the next
index build; cached dense embeddings are retained when their fingerprints match.

## Run evaluation

```bash
uv run python -m beir_scifact_rag.evaluation.run
```

Results are written to `evaluation_results/scifact/`. The SciFact benchmark
outputs are included in the repository for reproducibility. By default,
evaluation reads the test qrels split and runs BM25, Dense, and Hybrid Weighted
RRF over every test query with positive qrels. Set `EVALUATION_SPLIT=train`
only when you explicitly want to evaluate the training split. Set
`EVALUATION_MODE=reranker` to run the same baselines plus Hybrid + Reranker on
the first 50 eligible test queries:

```bash
EVALUATION_MODE=reranker uv run python -m beir_scifact_rag.evaluation.run
```

Each run records the selected `evaluation_split` in its `config.json`.

Query embeddings are precomputed and saved beside the index. The cache is
reused only when the query set, embedding model, and query prefix match.

Reported metrics include Precision, Recall, MAP, NDCG, and Success at 10 and
50; MRR@10; latency; and failed-query count. `TOP_K` and `EVALUATION_K`
control the metric cutoffs independently of retrieval depth, so changing
`CANDIDATE_K` does not change the reported metric cutoffs. Defaults are 10 and
50 respectively.

Each evaluation writes a `config.json` beside its metrics with the evaluation
mode, query-embedding cache status, retrieval depth (`CANDIDATE_K`), reranker
pool (`RERANK_CANDIDATE_K`), `RRF_K`, list weights, model names, prefixes, and
reranker device/batch/length settings.
Retrievers search 50 candidates by default; the top 10 fused results are sent
to the reranker. Weighted RRF defaults to equal BM25 and dense weights. These
settings are configurable through `.env` or the UI.

The published benchmark files are:

- `evaluation_results/scifact/aggregate.csv` — aggregate metrics by retriever
- `evaluation_results/scifact/per_query.csv` — per-query metrics
- `evaluation_results/scifact/runs.json` — saved ranked results
- `evaluation_results/scifact/config.json` — settings used for the run

## Streamlit experiment UI

Install dependencies and launch the UI from the repository root:

```bash
uv sync
uv run streamlit run src/beir_scifact_rag/ui.py
```

The UI can download SciFact, FiQA, or NFCorpus, set dense chunk size and
overlap, build the full-document BM25 and chunk-level dense indexes, and
choose all-query Hybrid retrieval or a 50-query reranker comparison. Indexes
and query-embedding caches are saved under `artifacts/indexes/by-config/` and
reused when the dataset contents and index configuration match. Experiment
results are stored under `evaluation_results/runs/<run-id>/`, including a
`run_metadata.json` file with
the dataset, retrieval and reranker depths, RRF weights, models, prefixes,
and evaluation settings. An evaluation `config.json` is also saved beside
each run's results. The UI shows retrieval examples with query text, retrieved
document IDs, and relevant document IDs from qrels. Completed runs and their
metrics can be compared in the UI or exported as CSV.

## Source layout

```text
src/beir_scifact_rag/
├── download_datasets/ BEIR dataset download utilities
├── indexing/      BM25 and dense index construction
├── retrieval/     Hybrid retrieval and reranking
├── evaluation/    Benchmark runner
├── ui.py          Streamlit experiment interface
└── config.py      Environment and model configuration
```

Suggested data layout as the project grows:

```text
datasets/<dataset>/                    downloaded source data
src/beir_scifact_rag/                   application package and UI
artifacts/indexes/by-config/<dataset>/<key>/ reusable indexes by configuration
evaluation_results/runs/<run-id>/       immutable evaluation outputs + metadata
```

## Git hygiene

The following local artifacts are intentionally excluded from commits:

- `.env` and secret files
- `datasets/`
- `artifacts/indexes/`
- `src/knowledge_base/`
- generated evaluation output except the published SciFact benchmark in
  `evaluation_results/scifact/`
- local notes and OS metadata

To inspect what would be committed before pushing:

```bash
git status --short
git check-ignore -v datasets/scifact/corpus.parquet \
  artifacts/indexes/scifact/chroma/chroma.sqlite3 \
  .env
```
