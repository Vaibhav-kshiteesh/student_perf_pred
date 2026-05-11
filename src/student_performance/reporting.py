from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def write_reports(
    metrics: dict[str, float | str],
    predictions: pd.DataFrame,
    feature_importance: pd.DataFrame,
    metrics_path: Path,
    predictions_path: Path,
    feature_importance_path: Path,
    report_path: Path,
    figure_paths: list[Path],
    rows: int,
) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions.to_csv(predictions_path, index=False)
    feature_importance.to_csv(feature_importance_path, index=False)
    _write_markdown_report(metrics, predictions, feature_importance, report_path, figure_paths, rows)


def _write_markdown_report(
    metrics: dict[str, float | str],
    predictions: pd.DataFrame,
    feature_importance: pd.DataFrame,
    report_path: Path,
    figure_paths: list[Path],
    rows: int,
) -> None:
    top_features = _markdown_table(feature_importance.head(8))
    sample_predictions = _markdown_table(predictions.head(8))
    figure_list = "\n".join(f"- `{path.as_posix()}`" for path in figure_paths)
    report = f"""# Student Performance Prediction Model Report

## Dataset

- Rows after cleaning: `{rows}`
- Target variable: `final_score`
- Model backend used in this run: `{metrics["backend"]}`
- Model selected: `{metrics["model_name"]}`

## Evaluation Metrics

- MAE: `{metrics["mae"]}`
- RMSE: `{metrics["rmse"]}`
- R2 score: `{metrics["r2_score"]}`

## Top Features

{top_features}

## Sample Predictions

{sample_predictions}

## Generated Visuals

{figure_list}

## Interpretation

The model predicts final score from attendance, study hours, previous score,
assignment completion, internal marks, and categorical student attributes.
Lower MAE and RMSE indicate better prediction accuracy, while a higher R2 score
shows that the model explains more variance in the final score.
"""
    report_path.write_text(report, encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in frame.itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.3f}".rstrip("0").rstrip("."))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)
