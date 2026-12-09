"""
Reproducible test demonstrating Cartesian row multiplication in the SQL views
`student_complete_profile` and `high_risk_students` defined in
`students_mh_database_schema.sql`.

Run:
    pytest backend/tests/test_view_row_multiplication.py -v
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "students_mh_database_schema.sql"


class TestSQLViewRowMultiplication(unittest.TestCase):
    def test_views_multiply_rows_for_multi_record_student(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        conn = sqlite3.connect(":memory:")
        conn.executescript(schema_sql)
        cur = conn.cursor()

        # Insert 1 student with 1 row in each table -> 1 row in each view
        cur.execute(
            """
            INSERT INTO students (
                student_id, age, course, gender, cgpa, semester_credit_load, residence_type
            ) VALUES (1, 21, 'Computer Science', 'Male', 3.4, 22, 'On-Campus')
            """
        )
        cur.execute(
            """
            INSERT INTO mental_health_assessments (
                student_id, assessment_date, stress_level, depression_score, anxiety_score, mental_health_score
            ) VALUES (1, '2026-12-01', 4, 4, 4, 0.80)
            """
        )
        cur.execute(
            """
            INSERT INTO lifestyle_factors (
                student_id, recorded_date, sleep_quality, physical_activity, diet_quality
            ) VALUES (1, '2026-12-01', 'Poor', 'Low', 'Average')
            """
        )
        cur.execute(
            """
            INSERT INTO social_factors (
                student_id, recorded_date, social_support, relationship_status, substance_use, extracurricular_involvement
            ) VALUES (1, '2026-12-01', 'Moderate', 'Single', 'Never', 'Moderate')
            """
        )
        cur.execute(
            """
            INSERT INTO support_services (
                student_id, service_date, counseling_service_use
            ) VALUES (1, '2026-12-01', 'Never')
            """
        )
        cur.execute(
            """
            INSERT INTO medical_history (student_id, family_history_mental_health, chronic_illness)
            VALUES (1, 0, 0)
            """
        )
        cur.execute(
            """
            INSERT INTO stress_factors (student_id, recorded_date, financial_stress)
            VALUES (1, '2026-12-01', 3)
            """
        )
        cur.execute(
            """
            INSERT INTO ml_predictions (
                student_id, predicted_stress_level, composite_mental_health_score, risk_level, model_version
            ) VALUES (1, 4.0, 0.80, 'High', 'StudentMH_v1.0.0')
            """
        )

        baseline_profile_rows = cur.execute(
            "SELECT COUNT(*) FROM student_complete_profile WHERE student_id = 1"
        ).fetchone()[0]
        baseline_high_risk_rows = cur.execute(
            "SELECT COUNT(*) FROM high_risk_students WHERE student_id = 1"
        ).fetchone()[0]
        self.assertEqual(baseline_profile_rows, 1)
        self.assertEqual(baseline_high_risk_rows, 1)

        # Add longitudinal rows: +1 assessment (different date), +1 support_services, +1 ml_prediction
        cur.execute(
            """
            INSERT INTO mental_health_assessments (
                student_id, assessment_date, stress_level, depression_score, anxiety_score, mental_health_score
            ) VALUES (1, '2026-12-08', 5, 4, 4, 0.86)
            """
        )
        cur.execute(
            """
            INSERT INTO support_services (
                student_id, service_date, counseling_service_use
            ) VALUES (1, '2026-12-08', 'Occasionally')
            """
        )
        cur.execute(
            """
            INSERT INTO ml_predictions (
                student_id, predicted_stress_level, composite_mental_health_score, risk_level, model_version
            ) VALUES (1, 4.3, 0.86, 'Critical', 'StudentMH_v1.0.0')
            """
        )

        # 2 assessments x 2 support_services = 4 rows for 1 student
        multi_profile_rows = cur.execute(
            "SELECT COUNT(*) FROM student_complete_profile WHERE student_id = 1"
        ).fetchone()[0]
        # 2 ml_predictions (both High/Critical) x 2 assessments = 4 rows for 1 student
        multi_high_risk_rows = cur.execute(
            "SELECT COUNT(*) FROM high_risk_students WHERE student_id = 1"
        ).fetchone()[0]

        self.assertEqual(multi_profile_rows, 4)
        self.assertEqual(multi_high_risk_rows, 4)
        conn.close()


if __name__ == "__main__":
    unittest.main()
