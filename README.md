# Student Performance Prediction Model

End-to-end academic project for predicting student final exam performance using
regression techniques.

## Project Objective

Build a machine learning workflow that predicts a student's final score using
attendance, study hours, previous score, assignments, internal marks, and
demographic/academic context.

## What This Project Covers

- Dataset generation and loading
- Missing value handling
- Feature engineering and preprocessing
- Regression model training
- Model evaluation using MAE, RMSE, and R2 score
- Actual vs predicted comparison
- Residual analysis
- Feature impact summary
- Exported reports and saved model artifact

## Project Structure

```text
student_performance_prediction_model/
  run_project.py
  requirements.txt
  data/
    raw/
    processed/
  models/
  reports/
    figures/
  src/
    student_performance/
  tests/
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run End To End

Generate sample data and train the model:

```powershell
python run_project.py --source sample
```

Use your own CSV:

```powershell
python run_project.py --source local --input-csv data\raw\student_performance.csv
```

The training code uses a Scikit-learn pipeline automatically when Scikit-learn
is installed. If Scikit-learn is unavailable, it falls back to a NumPy ridge
regression implementation so the project can still be verified end to end.

Your local CSV should contain these columns:

```text
student_id,gender,age,department,parental_education,family_income_level,
internet_access,attendance_pct,study_hours_per_week,previous_score,
assignments_completed_pct,internal_marks,extracurricular,part_time_job,
final_score
```

## Outputs

```text
data/raw/student_performance.csv
data/processed/clean_student_performance.csv
reports/model_metrics.json
reports/predictions.csv
reports/feature_importance.csv
reports/model_report.md
reports/figures/actual_vs_predicted.html
reports/figures/residual_distribution.html
reports/figures/feature_importance.html
models/student_performance_model.json
```

If Scikit-learn is installed, the pipeline also exports:

```text
models/student_performance_model.joblib
```

## Run Tests

```powershell
python -m unittest discover -s tests
```

## Resume-Ready Summary

Student Performance Prediction Model | Oct 2025 - Dec 2025 | Academic Project

- Developed a regression-based machine learning model to predict student
  academic performance.
- Cleaned and preprocessed student datasets using Pandas and handled missing
  values efficiently.
- Used Scikit-learn-style model building and evaluation with MAE, RMSE, and R2
  performance metrics.
- Visualized model insights, residuals, and actual vs predicted results.
