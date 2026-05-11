from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "final_score"
NUMERIC_FEATURES = [
    "age",
    "attendance_pct",
    "study_hours_per_week",
    "previous_score",
    "assignments_completed_pct",
    "internal_marks",
]
CATEGORICAL_FEATURES = [
    "gender",
    "department",
    "parental_education",
    "family_income_level",
    "internet_access",
    "extracurricular",
    "part_time_job",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class TrainingResult:
    backend: str
    model_name: str
    metrics: dict[str, float | str]
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame
    model_artifact: dict[str, object]


def train_and_evaluate(data: pd.DataFrame, models_dir: Path, seed: int = 42) -> TrainingResult:
    try:
        return _train_with_sklearn(data, models_dir, seed)
    except ModuleNotFoundError:
        return _train_with_numpy(data, seed)


def _train_with_sklearn(data: pd.DataFrame, models_dir: Path, seed: int) -> TrainingResult:
    from joblib import dump
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    x = data[FEATURE_COLUMNS]
    y = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=seed)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    candidates = {
        "Ridge Regression": Ridge(alpha=1.2),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=180,
            min_samples_leaf=4,
            random_state=seed,
        ),
    }

    fitted_models = {}
    metrics_by_model = {}
    for model_name, estimator in candidates.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics_by_model[model_name] = _metrics(y_test, predictions)
        fitted_models[model_name] = pipeline

    best_model_name = min(metrics_by_model, key=lambda name: metrics_by_model[name]["rmse"])
    best_model = fitted_models[best_model_name]
    y_pred = best_model.predict(x_test)
    metrics = {
        "backend": "scikit-learn",
        "model_name": best_model_name,
        **_metrics(y_test, y_pred),
    }
    predictions = _prediction_frame(data, x_test.index, y_test, y_pred)
    importance = _sklearn_feature_importance(best_model, best_model_name)

    models_dir.mkdir(parents=True, exist_ok=True)
    dump(best_model, models_dir / "student_performance_model.joblib")

    return TrainingResult(
        backend="scikit-learn",
        model_name=best_model_name,
        metrics=metrics,
        predictions=predictions,
        feature_importance=importance,
        model_artifact={"backend": "scikit-learn", "model_name": best_model_name},
    )


def _train_with_numpy(data: pd.DataFrame, seed: int) -> TrainingResult:
    train_idx, test_idx = _split_indices(len(data), test_size=0.2, seed=seed)
    train = data.iloc[train_idx].copy()
    test = data.iloc[test_idx].copy()

    x_train, x_test, feature_names, means, stds = _encode_for_numpy(train, test)
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)

    x_train_with_intercept = np.column_stack([np.ones(len(x_train)), x_train])
    x_test_with_intercept = np.column_stack([np.ones(len(x_test)), x_test])

    alpha = 1.0
    regularizer = np.eye(x_train_with_intercept.shape[1]) * alpha
    regularizer[0, 0] = 0
    coefficients = np.linalg.pinv(
        x_train_with_intercept.T @ x_train_with_intercept + regularizer
    ) @ x_train_with_intercept.T @ y_train
    y_pred = x_test_with_intercept @ coefficients
    y_pred = np.clip(y_pred, 0, 100)

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": np.abs(coefficients[1:]),
            "coefficient": coefficients[1:],
        }
    ).sort_values("importance", ascending=False)

    metrics = {
        "backend": "numpy_fallback",
        "model_name": "Ridge Linear Regression",
        **_metrics(y_test, y_pred),
    }

    return TrainingResult(
        backend="numpy_fallback",
        model_name="Ridge Linear Regression",
        metrics=metrics,
        predictions=_prediction_frame(data, test.index, y_test, y_pred),
        feature_importance=importance,
        model_artifact={
            "backend": "numpy_fallback",
            "model_name": "Ridge Linear Regression",
            "intercept": float(coefficients[0]),
            "features": feature_names,
            "coefficients": [float(value) for value in coefficients[1:]],
            "numeric_means": means,
            "numeric_stds": stds,
        },
    )


def save_model_artifact(result: TrainingResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.model_artifact, indent=2), encoding="utf-8")


def _split_indices(size: int, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(size)
    rng.shuffle(indices)
    test_count = max(1, int(size * test_size))
    return indices[test_count:], indices[:test_count]


def _encode_for_numpy(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float], dict[str, float]]:
    train_features = train[FEATURE_COLUMNS].copy()
    test_features = test[FEATURE_COLUMNS].copy()

    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for column in NUMERIC_FEATURES:
        mean = float(train_features[column].mean())
        std = float(train_features[column].std(ddof=0))
        if std == 0:
            std = 1.0
        means[column] = mean
        stds[column] = std
        train_features[column] = (train_features[column] - mean) / std
        test_features[column] = (test_features[column] - mean) / std

    combined = pd.concat([train_features, test_features], axis=0)
    encoded = pd.get_dummies(combined, columns=CATEGORICAL_FEATURES, drop_first=False, dtype=float)
    train_encoded = encoded.iloc[: len(train_features)]
    test_encoded = encoded.iloc[len(train_features) :]
    return (
        train_encoded.to_numpy(dtype=float),
        test_encoded.to_numpy(dtype=float),
        list(encoded.columns),
        means,
        stds,
    )


def _metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred, dtype=float)
    error = y_true_array - y_pred_array
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    denominator = float(np.sum((y_true_array - np.mean(y_true_array)) ** 2))
    r2 = 1.0 - float(np.sum(error**2)) / denominator if denominator else 0.0
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "r2_score": round(r2, 3)}


def _prediction_frame(
    data: pd.DataFrame,
    index: pd.Index,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    frame = data.loc[index, ["student_id", "department", "attendance_pct", "study_hours_per_week", "previous_score"]].copy()
    frame["actual_score"] = np.asarray(y_true, dtype=float).round(2)
    frame["predicted_score"] = np.asarray(y_pred, dtype=float).round(2)
    frame["prediction_error"] = (frame["actual_score"] - frame["predicted_score"]).round(2)
    return frame.sort_values("student_id")


def _sklearn_feature_importance(model, model_name: str) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        coefficients = values
    else:
        values = np.abs(estimator.coef_)
        coefficients = estimator.coef_
    return pd.DataFrame(
        {
            "feature": clean_names,
            "importance": values,
            "coefficient": coefficients,
            "model": model_name,
        }
    ).sort_values("importance", ascending=False)
