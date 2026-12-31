# Project consistency audit

Audit date: 2026-12-31

This note replaces the earlier review snapshot, which described several issues
that have since been fixed. It records the current state of the working tree.

## Confirmed current behavior

- Dataset downloads preserve train and test qrels separately. Evaluation uses
  test qrels by default and records the selected split.
- BM25 ranks complete documents. Dense retrieval aggregates chunk hits to one
  result per document before weighted RRF.
- Default evaluation uses all eligible queries. Reranker mode evaluates the
  first 50 eligible query IDs and records that limit.
- Default metric cutoffs are `TOP_K=10` and `EVALUATION_K=50`. The published
  aggregate contains metrics at `@10` and `@50` for 300 queries.
- The checked-in `config.json` records a hybrid run with 50 retrieval
  candidates, a 10-document reranker pool, equal RRF weights, and no reranker
  loaded. Its settings match the documented defaults.
- Tests use pytest, which is declared in `pyproject.toml`.
- Embedding calls use the model's native dimension (`truncate_dim=None`).

## Remaining engineering issues

### Index replacement is not atomic

`indexing/build.py` removes the existing Chroma directory before building its
replacement, then writes BM25, chunk metadata, document metadata, and the
manifest into the live index directory. A failed build can therefore leave a
partial index. A temporary build directory plus validation and atomic swap
would preserve the last working index.

### Imports initialize models and indexes

Importing `retrieval.pipeline` loads the embedding model and persisted indexes.
Importing `evaluation.run` reads data and prepares the query cache. Moving this
work behind explicit entry points would make helpers easier to import and
improve error handling in the UI and tests.

### Evaluation records failures but does not offer a fail-fast policy

`evaluate_system` catches any retrieval exception, records the query as failed,
and includes its empty result in the macro average. This is visible in the
output, but systemic failures can still produce a completed aggregate. A
configurable failure threshold would make benchmark validity clearer.

## Verification status

This audit compared source, configuration, documentation, tests, and checked-in
artifacts. The test suite was not run during this pass.
