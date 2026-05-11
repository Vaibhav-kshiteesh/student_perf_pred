from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    CLEAN_DATA_PATH,
    FEATURE_IMPORTANCE_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    MODELS_DIR,
    PREDICTIONS_PATH,
    RAW_DATA_PATH,
    REPORT_PATH,
)
from .data import clean_student_data, generate_sample_students, load_local_data, save_dataframe
from .modeling import save_model_artifact, train_and_evaluate
from .reporting import write_reports
from .visuals import create_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train student performance prediction model.")
    parser.add_argument("--source", choices=["sample", "local"], default="sample")
    parser.add_argument("--input-csv", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--rows", type=int, default=850)
    parser.add_argument("--seed", type=int, default=202512)
    return parser.parse_args()


def run_pipeline(source: str, input_csv: Path, rows: int, seed: int) -> dict[str, Path]:
    if source == "sample":
        raw = generate_sample_students(rows=rows, seed=seed)
        save_dataframe(raw, RAW_DATA_PATH)
    else:
        raw = load_local_data(input_csv)

    clean = clean_student_data(raw)
    save_dataframe(clean, CLEAN_DATA_PATH)

    result = train_and_evaluate(clean, MODELS_DIR, seed=42)
    figure_paths = create_figures(result.predictions, result.feature_importance, FIGURES_DIR)
    write_reports(
        metrics=result.metrics,
        predictions=result.predictions,
        feature_importance=result.feature_importance,
        metrics_path=METRICS_PATH,
        predictions_path=PREDICTIONS_PATH,
        feature_importance_path=FEATURE_IMPORTANCE_PATH,
        report_path=REPORT_PATH,
        figure_paths=figure_paths,
        rows=len(clean),
    )
    save_model_artifact(result, MODELS_DIR / "student_performance_model.json")

    return {
        "raw_data": RAW_DATA_PATH,
        "clean_data": CLEAN_DATA_PATH,
        "metrics": METRICS_PATH,
        "predictions": PREDICTIONS_PATH,
        "feature_importance": FEATURE_IMPORTANCE_PATH,
        "report": REPORT_PATH,
        "model": MODELS_DIR / "student_performance_model.json",
        "figures": FIGURES_DIR,
    }


def main() -> None:
    args = parse_args()
    outputs = run_pipeline(
        source=args.source,
        input_csv=args.input_csv,
        rows=args.rows,
        seed=args.seed,
    )
    print("Student performance prediction project completed.")
    for label, path in outputs.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
