"""Download one or more BEIR datasets into dataset-specific directories."""

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from datasets import load_dataset

load_dotenv()


def process_qrels_dataset(
    dataset: Mapping[str, Any],
    split: str,
) -> pd.DataFrame:
    """Transform one qrels split, keeping positive judgments per query."""
    if not split or split not in dataset:
        missing_splits = {split} if split else {"<empty>"}
    else:
        missing_splits = set()
    if missing_splits:
        raise ValueError(f"Qrels dataset is missing splits: {sorted(missing_splits)}")

    combined_df = pd.DataFrame(dataset[split])
    required_columns = {"query-id", "corpus-id", "score"}
    missing_columns = required_columns - set(combined_df.columns)
    if missing_columns:
        raise ValueError(f"Qrels dataset is missing columns: {sorted(missing_columns)}")

    relevant_df = combined_df[combined_df["score"] > 0]
    return (
        relevant_df.groupby("query-id", sort=False)["corpus-id"]
        .agg(list)
        .reset_index(name="corpus-ids")
    )


def download_dataset(dataset_name: str, output_root: Path) -> Path:
    name = dataset_name.lower().strip()
    dataset_dir = output_root / name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels_dataset = load_dataset(f"BeIR/{name}-qrels")
    required_splits = {"train", "test"}
    missing_splits = required_splits - set(qrels_dataset)
    if missing_splits:
        raise ValueError(
            f"Qrels dataset is missing splits: {sorted(missing_splits)}"
        )
    qrels_by_split = {
        split: process_qrels_dataset(qrels_dataset, split)
        for split in sorted(required_splits)
    }

    paths = {
        "corpus": dataset_dir / "corpus.parquet",
        "questions": dataset_dir / "questions.parquet",
        "qrels_train": dataset_dir / "qrels_train.parquet",
        "qrels_test": dataset_dir / "qrels_test.parquet",
    }
    corpus.to_parquet(paths["corpus"])
    queries.to_parquet(paths["questions"])
    for split, qrels in qrels_by_split.items():
        qrels.to_parquet(paths[f"qrels_{split}"], index=False)

    print(
        f"{name}: corpus={corpus.shape}, queries={queries.shape}, "
        f"qrels_train={qrels_by_split['train'].shape}, "
        f"qrels_test={qrels_by_split['test'].shape}"
    )
    print(f"Saved to {dataset_dir}")
    return dataset_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["scifact"],
        help="BEIR dataset names, for example scifact nfcorpus fiqa.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("datasets"))
    args = parser.parse_args()

    for dataset_name in args.datasets:
        download_dataset(dataset_name, args.output_root)


if __name__ == "__main__":
    main()
