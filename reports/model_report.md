# Student Performance Prediction Model Report

## Dataset

- Rows after cleaning: `850`
- Target variable: `final_score`
- Model backend used in this run: `numpy_fallback`
- Model selected: `Ridge Linear Regression`

## Evaluation Metrics

- MAE: `4.521`
- RMSE: `5.717`
- R2 score: `0.647`

## Top Features

| feature | importance | coefficient |
| --- | --- | --- |
| previous_score | 4.65 | 4.65 |
| study_hours_per_week | 3.936 | 3.936 |
| internal_marks | 2.906 | 2.906 |
| attendance_pct | 2.634 | 2.634 |
| parental_education_High School | 2.407 | -2.407 |
| parental_education_Post Graduate | 2.335 | 2.335 |
| assignments_completed_pct | 2.248 | 2.248 |
| family_income_level_High | 1.9 | 1.9 |

## Sample Predictions

| student_id | department | attendance_pct | study_hours_per_week | previous_score | actual_score | predicted_score | prediction_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| STU0001 | Management | 82.99 | 11.39 | 72.58 | 65.95 | 67.31 | -1.36 |
| STU0003 | Mechanical | 74.22 | 16.14 | 82.84 | 85.45 | 77.14 | 8.31 |
| STU0008 | Electronics | 89.2 | 14.345 | 70.69 | 80.36 | 73.56 | 6.8 |
| STU0010 | Electronics | 83.96 | 11.65 | 53.79 | 63.41 | 66.95 | -3.54 |
| STU0012 | Computer Science | 100 | 16.04 | 64.52 | 63.04 | 71.04 | -8 |
| STU0022 | Mechanical | 71.55 | 17.14 | 88.05 | 71.53 | 76.69 | -5.16 |
| STU0026 | Computer Science | 78.14 | 12.43 | 73.17 | 72.83 | 69.91 | 2.92 |
| STU0029 | Computer Science | 82.06 | 14.76 | 72.66 | 60.43 | 65.36 | -4.93 |

## Generated Visuals

- `C:/Users/aniskuku/Downloads/codex/student_performance_prediction_model/reports/figures/actual_vs_predicted.html`
- `C:/Users/aniskuku/Downloads/codex/student_performance_prediction_model/reports/figures/residual_distribution.html`
- `C:/Users/aniskuku/Downloads/codex/student_performance_prediction_model/reports/figures/feature_importance.html`

## Interpretation

The model predicts final score from attendance, study hours, previous score,
assignment completion, internal marks, and categorical student attributes.
Lower MAE and RMSE indicate better prediction accuracy, while a higher R2 score
shows that the model explains more variance in the final score.
