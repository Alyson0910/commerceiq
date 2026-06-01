import pandas as pd

from src.models.predict import (
    assign_probability_segment,
    build_prediction_output,
    select_best_model,
    select_best_threshold,
    summarize_prediction_output,
)


def test_build_prediction_output_uses_threshold() -> None:
    sessions = pd.DataFrame({"user_session": ["s1", "s2"]})

    output = build_prediction_output(sessions, [0.2, 0.8], threshold=0.7)

    assert output["predicted_purchase"].tolist() == [0, 1]


def test_select_best_model_uses_requested_metric(tmp_path) -> None:
    evaluation_file = tmp_path / "evaluation.csv"
    pd.DataFrame(
        {
            "model_name": ["a", "b"],
            "roc_auc": [0.7, 0.9],
        }
    ).to_csv(evaluation_file, index=False)

    assert select_best_model(evaluation_file=evaluation_file) == "b"


def test_select_best_threshold_uses_metric(tmp_path) -> None:
    threshold_file = tmp_path / "threshold.csv"
    pd.DataFrame(
        {
            "model_name": ["a", "a"],
            "threshold": [0.4, 0.8],
            "f1": [0.1, 0.5],
        }
    ).to_csv(threshold_file, index=False)

    assert select_best_threshold("a", threshold_file=threshold_file) == 0.8


def test_assign_probability_segment() -> None:
    assert assign_probability_segment(0.8) == "very_high"
    assert assign_probability_segment(0.6) == "high"
    assert assign_probability_segment(0.3) == "medium"
    assert assign_probability_segment(0.1) == "low"


def test_summarize_prediction_output_returns_metrics() -> None:
    prediction_output = pd.DataFrame(
        {
            "predicted_purchase": [1, 0],
            "purchase_probability": [0.8, 0.2],
            "probability_segment": ["very_high", "low"],
        }
    )

    summary = summarize_prediction_output(prediction_output)

    assert summary.loc[summary["metric"] == "sessions", "value"].item() == 2
