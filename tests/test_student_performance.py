import unittest

from student_performance.data import clean_student_data, generate_sample_students
from student_performance.modeling import train_and_evaluate


class StudentPerformanceTests(unittest.TestCase):
    def test_generate_sample_students_has_expected_columns_and_bounds(self):
        data = generate_sample_students(rows=120, seed=7)

        self.assertEqual(len(data), 120)
        self.assertIn("final_score", data.columns)
        self.assertGreaterEqual(data["final_score"].min(), 0)
        self.assertLessEqual(data["final_score"].max(), 100)

    def test_training_pipeline_returns_metrics(self):
        data = clean_student_data(generate_sample_students(rows=180, seed=11))
        result = train_and_evaluate(data, models_dir=__import__("pathlib").Path("models"), seed=3)

        self.assertIn("mae", result.metrics)
        self.assertIn("rmse", result.metrics)
        self.assertIn("r2_score", result.metrics)
        self.assertGreater(len(result.predictions), 0)


if __name__ == "__main__":
    unittest.main()
