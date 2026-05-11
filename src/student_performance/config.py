from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = RAW_DIR / "student_performance.csv"
CLEAN_DATA_PATH = PROCESSED_DIR / "clean_student_performance.csv"
PREDICTIONS_PATH = REPORTS_DIR / "predictions.csv"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
REPORT_PATH = REPORTS_DIR / "model_report.md"
