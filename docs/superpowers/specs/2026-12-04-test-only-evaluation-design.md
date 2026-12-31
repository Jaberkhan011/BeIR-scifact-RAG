# Test-only qrels and evaluation design

## Intent

Make the default benchmark scientifically comparable by evaluating only the BEIR test split. Preserve train and test qrels separately so the split choice is explicit and reproducible.

## Goals

- Download and save positive train and test qrels as separate artifacts.
- Default evaluation to `test`.
- Allow an explicit `EVALUATION_SPLIT` value for supported splits.
- Record the selected split in evaluation output metadata.
- Add regression tests preventing train qrels from entering a test evaluation.

## Non-goals

- Changing retrieval, fusion, reranking, metrics, or index construction.
- Reworking the UI beyond passing the selected split through the existing environment-based evaluation flow.
- Preserving the ambiguous combined `qrels.parquet` artifact as the default benchmark input.

## Approach

The downloader will emit `qrels_train.parquet` and `qrels_test.parquet`, using the existing positive-qrels transformation per split. The evaluator will resolve `EVALUATION_SPLIT` (default `test`) to the corresponding qrels path and reject unsupported or missing split files with a clear error. The selected split will be written to `config.json`.

The existing questions and corpus artifacts remain unchanged. Tests will cover split-specific qrels generation and evaluation query selection from a qrels mapping containing train-only and test-only IDs.

## Acceptance criteria

- A download writes distinct train/test qrels files.
- A default evaluation reads test qrels only.
- Selecting `train` is explicit and observable in output configuration.
- Unsupported split names fail before evaluation.
- All new tests pass; existing tests remain green.
