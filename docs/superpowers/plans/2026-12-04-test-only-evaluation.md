# Test-only qrels and evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make the default benchmark evaluate only BEIR test qrels while preserving train and test qrels as separate artifacts.

**Architecture:** Keep corpus and questions unchanged. Change the downloader to transform each qrels split independently and write `qrels_train.parquet` and `qrels_test.parquet`; change evaluation to resolve `EVALUATION_SPLIT` (default `test`) to one of those files and record the selected split in `config.json`.

**Tech Stack:** Python, pandas/Parquet, pytest, existing environment-variable configuration.

**Spec:** `docs/superpowers/specs/2026-12-04-test-only-evaluation-design.md`

## Global Constraints

- Default evaluation split is exactly `test`.
- Train and test qrels must remain separate.
- Do not change retrieval, fusion, reranking, metric definitions, or index construction.
- Unsupported or missing split files must fail clearly before evaluation.

## Review Focus

- A qrels dataset with both train and test splits must produce two independent files; train judgments must not appear in test output.
- A qrels dataset with no train split must report a clear validation error rather than raising `KeyError`.
- Default evaluation must read `qrels_test.parquet`.
- Explicit `EVALUATION_SPLIT=train` must read `qrels_train.parquet` and appear in run metadata.
- Unsupported split names and missing split files must fail with actionable errors.

### Task 1: Split qrels during download

**Files:**
- Modify: `src/beir_scifact_rag/download_datasets/download.py`
- Test: `tests/test_qrels_processing.py`

**Interfaces:**
- Add/retain `process_qrels_dataset(dataset: Mapping[str, Any], split: str) -> pd.DataFrame` as the split-specific transformation.
- `download_dataset(...)` writes `qrels_train.parquet` and `qrels_test.parquet`.

- [ ] **Step 1: Write failing tests**

  Add a test asserting train and test qrels are independently transformed, with a train-only document absent from the test result. Add a test asserting a missing requested split raises `ValueError` mentioning the split.

- [ ] **Step 2: Run the focused tests and verify they fail for the intended reason**

  Run: `pytest tests/test_qrels_processing.py -q`

- [ ] **Step 3: Implement split-specific transformation**

  Validate the requested split exists, validate qrels columns, filter positive scores, group by `query-id`, and write each split to its own output path. Remove the implicit train+test concatenation.

- [ ] **Step 4: Run focused tests and verify they pass**

  Run: `pytest tests/test_qrels_processing.py -q`

### Task 2: Select test qrels by default in evaluation

**Files:**
- Modify: `src/beir_scifact_rag/evaluation/run.py`
- Modify: `src/beir_scifact_rag/config.py` or add a small split-resolution helper only if needed
- Test: `tests/test_evaluation_selection.py` or a new focused evaluation configuration test

**Interfaces:**
- Evaluation reads `EVALUATION_SPLIT`, defaulting to `test`.
- Run metadata contains `evaluation_split`.

- [ ] **Step 1: Write failing tests**

  Test that default split resolution returns `qrels_test.parquet`, explicit `train` returns `qrels_train.parquet`, unsupported values raise `ValueError`, and the selected split is represented in the run configuration.

- [ ] **Step 2: Run the focused tests and verify they fail for the intended reason**

  Run: `pytest tests/test_evaluation_selection.py -q`

- [ ] **Step 3: Implement minimal split resolution and metadata**

  Resolve the split before reading qrels, use the split-specific filename, validate existence with a clear error, and include `evaluation_split` in `run_config`.

- [ ] **Step 4: Run focused tests and verify they pass**

  Run: `pytest tests/test_evaluation_selection.py -q`

### Task 3: Update documentation and run the full verification suite

**Files:**
- Modify: `README.md`
- Modify: `.env.example`

- [ ] **Step 1: Document test-only default and split artifacts**

  Explain that downloads create `qrels_train.parquet` and `qrels_test.parquet`, evaluation defaults to test, and `EVALUATION_SPLIT=train` is an explicit alternative.

- [ ] **Step 2: Run all tests and static compilation**

  Run: `pytest -q` and `python -m compileall -q src tests`

- [ ] **Step 3: Review the diff for P0 scope**

  Confirm no retrieval, fusion, reranking, metric, or index behavior changed.
