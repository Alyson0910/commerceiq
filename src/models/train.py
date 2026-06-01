from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.session_features import get_model_feature_columns
from src.models.evaluate import evaluate_binary_classifier
from src.utils.logging import get_logger
from src.utils.paths import MODEL_DIR, PROCESSED_DATA_DIR


logger = get_logger(__name__)

TARGET_COLUMN = "target_purchase"
SESSION_FEATURE_FILE = PROCESSED_DATA_DIR / "session_features.csv"
MODEL_PERFORMANCE_FILE = PROCESSED_DATA_DIR / "model_performance.csv"
MODEL_PREDICTIONS_FILE = PROCESSED_DATA_DIR / "model_test_predictions.csv"


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Build preprocessing steps shared by all models."""
    transformers = [
        (
            "numeric",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_features,
        )
    ]

    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers)


def build_logistic_regression_pipeline(
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
) -> Pipeline:
    """Build an interpretable baseline classifier."""
    preprocessor = build_preprocessor(numeric_features, categorical_features or [])

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def build_random_forest_pipeline(
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
) -> Pipeline:
    """Build a non-linear tree-based baseline classifier."""
    preprocessor = build_preprocessor(numeric_features, categorical_features or [])

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=5,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_xgboost_pipeline(
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
    scale_pos_weight: float = 1.0,
) -> Pipeline:
    """Build an XGBoost classifier pipeline."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("xgboost is required. Install dependencies with: pip install -r requirements.txt") from exc

    preprocessor = build_preprocessor(numeric_features, categorical_features or [])

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                    scale_pos_weight=scale_pos_weight,
                ),
            ),
        ]
    )


def load_session_features(feature_file: str | Path = SESSION_FEATURE_FILE) -> pd.DataFrame:
    """Load the session-level feature table for modeling."""
    path = Path(feature_file)
    if not path.exists():
        raise FileNotFoundError("Session feature file not found. Run: python main.py --build-features")

    data = pd.read_csv(path, parse_dates=["session_start", "session_end"])
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")
    return data


def time_based_train_test_split(
    data: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split session data by time to better simulate future prediction."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    sorted_data = data.sort_values("session_start").reset_index(drop=True)
    split_index = int(len(sorted_data) * (1 - test_size))
    if split_index <= 0 or split_index >= len(sorted_data):
        raise ValueError("Not enough rows to create a train/test split.")

    return sorted_data.iloc[:split_index].copy(), sorted_data.iloc[split_index:].copy()


def _positive_class_weight(y: pd.Series) -> float:
    positive_count = int(y.sum())
    negative_count = int(len(y) - positive_count)
    return negative_count / positive_count if positive_count else 1.0


def _predict_positive_probability(model: Pipeline, features: pd.DataFrame) -> pd.Series:
    probabilities = model.predict_proba(features)[:, 1]
    return pd.Series(probabilities, index=features.index)


def train_and_evaluate_models(
    feature_file: str | Path = SESSION_FEATURE_FILE,
    model_dir: str | Path = MODEL_DIR,
    performance_file: str | Path = MODEL_PERFORMANCE_FILE,
    predictions_file: str | Path = MODEL_PREDICTIONS_FILE,
    test_size: float = 0.2,
) -> pd.DataFrame:
    """Train Logistic Regression, Random Forest, and XGBoost models."""
    data = load_session_features(feature_file)
    feature_columns = get_model_feature_columns()
    missing_features = [column for column in feature_columns if column not in data.columns]
    if missing_features:
        raise ValueError(f"Missing model feature columns: {missing_features}")

    train_data, test_data = time_based_train_test_split(data, test_size=test_size)
    X_train = train_data[feature_columns]
    y_train = train_data[TARGET_COLUMN]
    X_test = test_data[feature_columns]
    y_test = test_data[TARGET_COLUMN]

    scale_pos_weight = _positive_class_weight(y_train)
    models = {
        "logistic_regression": build_logistic_regression_pipeline(feature_columns),
        "random_forest": build_random_forest_pipeline(feature_columns),
        "xgboost": build_xgboost_pipeline(feature_columns, scale_pos_weight=scale_pos_weight),
    }

    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    performance_rows = []
    prediction_output = test_data[["user_session", "session_start", TARGET_COLUMN]].copy()

    for model_name, model in models.items():
        logger.info("Training model: %s", model_name)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = _predict_positive_probability(model, X_test)
        metrics = evaluate_binary_classifier(y_test, y_pred, y_proba)

        performance_rows.append(
            {
                "model_name": model_name,
                "train_rows": len(train_data),
                "test_rows": len(test_data),
                "train_positive_rate": round(y_train.mean(), 6),
                "test_positive_rate": round(y_test.mean(), 6),
                **metrics.__dict__,
            }
        )
        prediction_output[f"{model_name}_purchase_probability"] = y_proba.values
        prediction_output[f"{model_name}_predicted_purchase"] = y_pred

        joblib.dump(model, model_path / f"{model_name}.joblib")
        logger.info("Saved model: %s", model_path / f"{model_name}.joblib")

    performance = pd.DataFrame(performance_rows).sort_values("roc_auc", ascending=False)
    performance.to_csv(performance_file, index=False)
    prediction_output.to_csv(predictions_file, index=False)

    logger.info("Model performance written to %s", performance_file)
    logger.info("Model test predictions written to %s", predictions_file)
    return performance
