from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class TrainingDataError(ValueError):
    """Raised when processed training data is missing or invalid."""


@dataclass(frozen=True)
class TrainingConfig:
    processed_dir: Path
    artifacts_dir: Path
    experiment_name: str
    max_iter: int
    run_output: Path


TARGET_COLUMN = "Class"


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train fraud model for MLflow Project CI.")
    parser.add_argument(
        "--processed-dir",
        default="namadataset_preprocessing",
        help="Directory containing processed train.csv and test.csv.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Directory for local training artifacts.",
    )
    parser.add_argument(
        "--experiment-name",
        default="credit-card-fraud-ci",
        help="MLflow experiment name.",
    )
    parser.add_argument("--max-iter", default=1000, type=int)
    parser.add_argument(
        "--run-output",
        default="run_metadata.json",
        help="Path for CI-readable run metadata.",
    )
    args = parser.parse_args()
    return TrainingConfig(
        processed_dir=Path(args.processed_dir),
        artifacts_dir=Path(args.artifacts_dir),
        experiment_name=args.experiment_name,
        max_iter=args.max_iter,
        run_output=Path(args.run_output),
    )


def load_dataset(processed_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise TrainingDataError(
            "Processed data not found. Expected train.csv and test.csv in "
            f"{processed_dir}."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    if TARGET_COLUMN not in train_df.columns or TARGET_COLUMN not in test_df.columns:
        raise TrainingDataError(f"Processed files must contain `{TARGET_COLUMN}` column.")

    x_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN].astype(int)
    x_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN].astype(int)
    return x_train, y_train, x_test, y_test


def evaluate_model(
    model: LogisticRegression,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    y_proba = model.predict_proba(x_test)[:, 1]
    y_pred = model.predict(x_test)
    return {
        "average_precision": average_precision_score(y_test, y_proba),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }


def save_confusion_matrix(
    model: LogisticRegression,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    artifacts_dir: Path,
) -> Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    output_path = artifacts_dir / "confusion_matrix.png"
    display = ConfusionMatrixDisplay.from_estimator(model, x_test, y_test)
    display.ax_.set_title("Logistic Regression Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path


def save_feature_columns(columns: list[str], artifacts_dir: Path) -> Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    output_path = artifacts_dir / "feature_columns.json"
    output_path.write_text(json.dumps(columns, indent=2), encoding="utf-8")
    return output_path


def train_model(config: TrainingConfig) -> dict[str, Any]:
    x_train, y_train, x_test, y_test = load_dataset(config.processed_dir)
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=config.max_iter,
        random_state=42,
    )

    if "MLFLOW_RUN_ID" not in os.environ:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment(config.experiment_name)
    mlflow.sklearn.autolog(log_models=True)
    with mlflow.start_run(run_name="ci_logistic_regression") as run:
        model.fit(x_train, y_train)
        metrics = evaluate_model(model, x_test, y_test)
        mlflow.log_metrics(metrics)
        mlflow.log_params(
            {
                "feature_count": x_train.shape[1],
                "train_rows": x_train.shape[0],
                "test_rows": x_test.shape[0],
            }
        )

        config.artifacts_dir.mkdir(parents=True, exist_ok=True)
        model_path = config.artifacts_dir / "model.joblib"
        joblib.dump(model, model_path)
        confusion_matrix_path = save_confusion_matrix(model, x_test, y_test, config.artifacts_dir)
        feature_columns_path = save_feature_columns(list(x_train.columns), config.artifacts_dir)

        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(confusion_matrix_path))
        mlflow.log_artifact(str(feature_columns_path))

        result = {
            "run_id": run.info.run_id,
            "model_uri": f"runs:/{run.info.run_id}/model",
            "metrics": metrics,
            "model_path": str(model_path),
        }
        config.run_output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result


def main() -> None:
    config = parse_args()
    result = train_model(config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
