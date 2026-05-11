from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "student_id",
    "gender",
    "age",
    "department",
    "parental_education",
    "family_income_level",
    "internet_access",
    "attendance_pct",
    "study_hours_per_week",
    "previous_score",
    "assignments_completed_pct",
    "internal_marks",
    "extracurricular",
    "part_time_job",
    "final_score",
]


def generate_sample_students(rows: int = 850, seed: int = 202512) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    departments = ["Computer Science", "Electronics", "Mechanical", "Civil", "Management"]
    parental_education = ["High School", "Diploma", "Graduate", "Post Graduate"]
    income_levels = ["Low", "Middle", "High"]

    data = pd.DataFrame(
        {
            "student_id": [f"STU{index:04d}" for index in range(1, rows + 1)],
            "gender": rng.choice(["Female", "Male"], rows, p=[0.48, 0.52]),
            "age": rng.integers(17, 24, rows),
            "department": rng.choice(departments, rows, p=[0.34, 0.22, 0.16, 0.12, 0.16]),
            "parental_education": rng.choice(parental_education, rows, p=[0.18, 0.21, 0.42, 0.19]),
            "family_income_level": rng.choice(income_levels, rows, p=[0.28, 0.54, 0.18]),
            "internet_access": rng.choice(["Yes", "No"], rows, p=[0.86, 0.14]),
            "attendance_pct": np.clip(rng.normal(78, 12, rows), 35, 100),
            "study_hours_per_week": np.clip(rng.normal(14, 5.2, rows), 1, 35),
            "previous_score": np.clip(rng.normal(68, 13.5, rows), 25, 98),
            "assignments_completed_pct": np.clip(rng.normal(81, 14, rows), 20, 100),
            "internal_marks": np.clip(rng.normal(32, 7.5, rows), 8, 50),
            "extracurricular": rng.choice(["Yes", "No"], rows, p=[0.42, 0.58]),
            "part_time_job": rng.choice(["Yes", "No"], rows, p=[0.18, 0.82]),
        }
    )

    education_effect = data["parental_education"].map(
        {"High School": -2.0, "Diploma": -0.6, "Graduate": 1.2, "Post Graduate": 2.4}
    )
    income_effect = data["family_income_level"].map({"Low": -1.6, "Middle": 0.4, "High": 1.8})
    internet_effect = data["internet_access"].map({"Yes": 1.2, "No": -2.2})
    extracurricular_effect = data["extracurricular"].map({"Yes": 0.9, "No": 0.0})
    job_effect = data["part_time_job"].map({"Yes": -2.8, "No": 0.4})
    department_effect = data["department"].map(
        {
            "Computer Science": 1.6,
            "Electronics": 0.7,
            "Mechanical": -0.2,
            "Civil": -0.4,
            "Management": 0.5,
        }
    )
    noise = rng.normal(0, 5.4, rows)

    final_score = (
        0.34 * data["previous_score"]
        + 0.22 * data["attendance_pct"]
        + 0.82 * data["study_hours_per_week"]
        + 0.17 * data["assignments_completed_pct"]
        + 0.38 * data["internal_marks"]
        + education_effect
        + income_effect
        + internet_effect
        + extracurricular_effect
        + job_effect
        + department_effect
        + noise
        - 13
    )
    data["final_score"] = np.clip(final_score, 0, 100).round(2)

    for column, missing_rate in {
        "attendance_pct": 0.025,
        "study_hours_per_week": 0.035,
        "previous_score": 0.02,
        "assignments_completed_pct": 0.03,
        "parental_education": 0.02,
        "internet_access": 0.012,
    }.items():
        mask = rng.random(rows) < missing_rate
        data.loc[mask, column] = np.nan

    numeric_columns = [
        "attendance_pct",
        "study_hours_per_week",
        "previous_score",
        "assignments_completed_pct",
        "internal_marks",
        "final_score",
    ]
    data[numeric_columns] = data[numeric_columns].round(2)
    return data


def load_local_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
    return data[REQUIRED_COLUMNS].copy()


def clean_student_data(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.drop_duplicates(subset=["student_id"]).copy()
    numeric_columns = [
        "age",
        "attendance_pct",
        "study_hours_per_week",
        "previous_score",
        "assignments_completed_pct",
        "internal_marks",
        "final_score",
    ]
    categorical_columns = [
        "gender",
        "department",
        "parental_education",
        "family_income_level",
        "internet_access",
        "extracurricular",
        "part_time_job",
    ]

    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    for column in categorical_columns:
        cleaned[column] = cleaned[column].fillna(cleaned[column].mode().iloc[0])

    cleaned["age"] = cleaned["age"].clip(15, 30).round().astype(int)
    cleaned["attendance_pct"] = cleaned["attendance_pct"].clip(0, 100)
    cleaned["study_hours_per_week"] = cleaned["study_hours_per_week"].clip(0, 60)
    cleaned["previous_score"] = cleaned["previous_score"].clip(0, 100)
    cleaned["assignments_completed_pct"] = cleaned["assignments_completed_pct"].clip(0, 100)
    cleaned["internal_marks"] = cleaned["internal_marks"].clip(0, 50)
    cleaned["final_score"] = cleaned["final_score"].clip(0, 100)
    cleaned["performance_band"] = pd.cut(
        cleaned["final_score"],
        bins=[-0.01, 40, 60, 75, 100],
        labels=["Needs Improvement", "Average", "Good", "Excellent"],
    ).astype(str)
    return cleaned


def save_dataframe(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
