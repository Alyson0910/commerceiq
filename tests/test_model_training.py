import pandas as pd

from src.features.session_features import get_model_feature_columns
from src.models.train import time_based_train_test_split, train_and_evaluate_models


def _make_session_features() -> pd.DataFrame:
    rows = []
    feature_columns = get_model_feature_columns()
    for index in range(30):
        row = {
            "user_session": f"s{index}",
            "user_id": index,
            "session_start": pd.Timestamp("2020-01-01") + pd.Timedelta(minutes=index),
            "session_end": pd.Timestamp("2020-01-01") + pd.Timedelta(minutes=index + 1),
            "target_purchase": 1 if index % 5 == 0 else 0,
        }
        for feature in feature_columns:
            row[feature] = float((index % 7) + 1)
        row["has_cart"] = 1 if index % 3 == 0 else 0
        row["session_start_hour"] = row["session_start"].hour
        row["session_start_dayofweek"] = row["session_start"].dayofweek
        rows.append(row)
    return pd.DataFrame(rows)


def test_time_based_train_test_split_uses_latest_rows_for_test() -> None:
    data = _make_session_features()

    train_data, test_data = time_based_train_test_split(data, test_size=0.2)

    assert len(train_data) == 24
    assert len(test_data) == 6
    assert train_data["session_start"].max() <= test_data["session_start"].min()


def test_train_and_evaluate_models_writes_outputs(tmp_path) -> None:
    feature_file = tmp_path / "session_features.csv"
    performance_file = tmp_path / "model_performance.csv"
    predictions_file = tmp_path / "model_test_predictions.csv"
    model_dir = tmp_path / "models"
    _make_session_features().to_csv(feature_file, index=False)

    performance = train_and_evaluate_models(
        feature_file=feature_file,
        model_dir=model_dir,
        performance_file=performance_file,
        predictions_file=predictions_file,
        test_size=0.2,
    )

    assert set(performance["model_name"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert performance_file.exists()
    assert predictions_file.exists()
    assert (model_dir / "logistic_regression.joblib").exists()
