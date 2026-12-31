import pandas as pd
import pytest

from beir_scifact_rag.download_datasets.download import process_qrels_dataset


def test_process_qrels_dataset_filters_positive_scores_for_one_split(tmp_path):
    dataset = {
        "train": [
            {"query-id": "q1", "corpus-id": "d1", "score": 1},
            {"query-id": "q1", "corpus-id": "d2", "score": 0},
        ],
        "test": [
            {"query-id": "q1", "corpus-id": "d3", "score": 2},
            {"query-id": "q2", "corpus-id": "d4", "score": 1},
        ],
    }

    result = process_qrels_dataset(dataset, "test")

    assert list(result.columns) == ["query-id", "corpus-ids"]
    assert result.to_dict("records") == [
        {"query-id": "q1", "corpus-ids": ["d3"]},
        {"query-id": "q2", "corpus-ids": ["d4"]},
    ]

    output_path = tmp_path / "qrels.parquet"
    result.to_parquet(output_path, index=False)
    saved_result = pd.read_parquet(output_path)
    saved_records = [
        {"query-id": row["query-id"], "corpus-ids": list(row["corpus-ids"])}
        for row in saved_result.to_dict("records")
    ]
    assert saved_records == result.to_dict("records")


def test_process_qrels_dataset_rejects_missing_split():
    with pytest.raises(ValueError, match="missing splits"):
        process_qrels_dataset({"test": []}, "train")


def test_process_qrels_dataset_keeps_train_and_test_judgments_separate():
    dataset = {
        "train": [
            {"query-id": "q1", "corpus-id": "train-doc", "score": 1},
        ],
        "test": [
            {"query-id": "q1", "corpus-id": "test-doc", "score": 1},
        ],
    }

    train = process_qrels_dataset(dataset, "train")
    test = process_qrels_dataset(dataset, "test")

    assert train.to_dict("records") == [
        {"query-id": "q1", "corpus-ids": ["train-doc"]},
    ]
    assert test.to_dict("records") == [
        {"query-id": "q1", "corpus-ids": ["test-doc"]},
    ]
