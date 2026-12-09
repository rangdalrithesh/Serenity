"""
Verification tests for Serenity ML service, feature mapping, fallback, and Flask API.

Run from repo root:
    python -m unittest discover -s backend/tests -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services import ml_service  # noqa: E402


class TestMLService(unittest.TestCase):
    def setUp(self) -> None:
        ml_service.reset_model_cache()

    def test_sample_prediction_bounds_and_keys(self) -> None:
        payload = {
            "meme_mood": "spiky",
            "binge_episodes": 3,
            "course_stress": 7,
            "relationship_status": "single",
            "substance_use": "rarely",
            "sleep_quality": 2,
            "social_support": 3,
            "financial_stress": 4,
            "physical_activity": "low",
            "diet_quality": "poor",
            "semester_credit_load": 26,
            "cgpa": 3.1,
            "age": 21,
        }
        res = ml_service.predict_stress(payload)
        self.assertIn("final_score", res)
        self.assertIn("top_contributing_factor", res)
        self.assertIn("risk_level", res)
        self.assertIn("source", res)
        self.assertEqual(res["source"], "random_forest")
        self.assertGreaterEqual(res["final_score"], 0.0)
        self.assertLessEqual(res["final_score"], 1.0)
        self.assertIn(res["risk_level"], {"Low", "Moderate", "High", "Critical"})
        self.assertIsInstance(res["top_contributing_factor"], str)
        self.assertTrue(len(res["top_contributing_factor"]) > 0)

    def test_minimal_payload_uses_training_defaults(self) -> None:
        payload = {
            "meme_mood": "soft",
            "binge_episodes": 0,
            "course_stress": 2,
            "relationship_status": "complicated",
            "substance_use": "never",
            "sleep_quality": 5,
            "social_support": 5,
        }
        res = ml_service.predict_stress(payload)
        self.assertEqual(res["source"], "random_forest")
        self.assertGreaterEqual(res["final_score"], 0.0)
        self.assertLessEqual(res["final_score"], 1.0)

    def test_every_parameter_mapping_and_clamping(self) -> None:
        predictor = ml_service.get_model()
        self.assertIsNotNone(predictor)
        defaults = dict(predictor.processor.feature_defaults)

        # Sleep quality 1-5
        for sq, expected in [(1, "Poor"), (2, "Poor"), (3, "Average"), (4, "Good"), (5, "Good")]:
            mapped = ml_service.map_checkin_to_features({"sleep_quality": sq}, defaults)
            self.assertEqual(mapped["Sleep_Quality"], expected)

        # Social support 1-5
        for ss, expected in [(1, "Low"), (2, "Low"), (3, "Moderate"), (4, "High"), (5, "High")]:
            mapped = ml_service.map_checkin_to_features({"social_support": ss}, defaults)
            self.assertEqual(mapped["Social_Support"], expected)

        # Substance use
        for su, expected in [
            ("never", "Never"),
            ("rarely", "Occasionally"),
            ("sometimes", "Occasionally"),
            ("often", "Frequently"),
        ]:
            mapped = ml_service.map_checkin_to_features({"substance_use": su}, defaults)
            self.assertEqual(mapped["Substance_Use"], expected)

        # Relationship status
        for rs, expected in [
            ("single", "Single"),
            ("in_relationship", "In a Relationship"),
            ("married", "Married"),
            ("complicated", defaults["Relationship_Status"]),
            ("prefer_not", defaults["Relationship_Status"]),
        ]:
            mapped = ml_service.map_checkin_to_features({"relationship_status": rs}, defaults)
            self.assertEqual(mapped["Relationship_Status"], expected)

        # course_stress / binge_episodes must NOT overwrite Financial_Stress / Semester_Credit_Load
        mapped_unrelated = ml_service.map_checkin_to_features(
            {"course_stress": 10, "binge_episodes": 10}, defaults
        )
        self.assertEqual(mapped_unrelated["Financial_Stress"], defaults["Financial_Stress"])
        self.assertEqual(mapped_unrelated["Semester_Credit_Load"], defaults["Semester_Credit_Load"])

        # High-signal fields & out-of-range clamping
        mapped_high = ml_service.map_checkin_to_features(
            {
                "financial_stress": 99,
                "physical_activity": "HIGH",
                "diet_quality": "GOOD",
                "semester_credit_load": 100,
                "cgpa": 4.9,
                "age": 10,
            },
            defaults,
        )
        self.assertEqual(mapped_high["Financial_Stress"], 5.0)
        self.assertEqual(mapped_high["Physical_Activity"], "High")
        self.assertEqual(mapped_high["Diet_Quality"], "Good")
        self.assertEqual(mapped_high["Semester_Credit_Load"], 35.0)
        self.assertEqual(mapped_high["CGPA"], 4.0)
        self.assertEqual(mapped_high["Age"], 16.0)

        # Single-row nominal encoding check (must set Relationship_Status_Single=1)
        df_encoded = predictor.processor.preprocess_features(
            ml_service.pd.DataFrame([ml_service.map_checkin_to_features({"relationship_status": "single"}, defaults)]),
            fit=False,
        )
        self.assertEqual(int(df_encoded.iloc[0]["Relationship_Status_Single"]), 1)
        self.assertEqual(int(df_encoded.iloc[0]["Relationship_Status_Married"]), 0)

        df_rel = predictor.processor.preprocess_features(
            ml_service.pd.DataFrame([ml_service.map_checkin_to_features({"relationship_status": "in_relationship"}, defaults)]),
            fit=False,
        )
        self.assertEqual(int(df_rel.iloc[0]["Relationship_Status_Single"]), 0)
        self.assertEqual(int(df_rel.iloc[0]["Relationship_Status_Married"]), 0)

    def test_missing_model_falls_back_to_heuristic(self) -> None:
        missing_path = Path("non_existent_model_12345.pkl")
        res = ml_service.predict_stress(
            {
                "meme_mood": "overwhelmed",
                "binge_episodes": 5,
                "course_stress": 8,
                "relationship_status": "complicated",
                "substance_use": "sometimes",
                "sleep_quality": 2,
                "social_support": 2,
            },
            model_path=missing_path,
        )
        self.assertEqual(res["source"], "heuristic")
        self.assertGreaterEqual(res["final_score"], 0.0)
        self.assertLessEqual(res["final_score"], 1.0)
        self.assertIn(res["risk_level"], {"Low", "Moderate", "High", "Critical"})

        fi_fallback = ml_service.get_feature_importance(model_path=missing_path)
        self.assertEqual(len(fi_fallback), 7)

    def test_grouped_feature_importance_sorted_and_sums_to_one(self) -> None:
        fi = ml_service.get_feature_importance()
        self.assertEqual(len(fi), 17)
        contributions = [item["contribution"] for item in fi]
        self.assertEqual(contributions, sorted(contributions, reverse=True))
        self.assertAlmostEqual(sum(contributions), 1.0, places=2)
        for item in fi:
            self.assertIn("factor", item)
            self.assertIn("contribution", item)

    def test_ensure_model_exists_trains_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_model = Path(tmp) / "auto_trained.pkl"
            # Missing dataset -> False
            self.assertFalse(
                ml_service.ensure_model_exists(
                    model_path=tmp_model,
                    dataset_path=Path(tmp) / "missing.csv",
                )
            )
            # Present dataset -> True and creates model file
            self.assertTrue(ml_service.ensure_model_exists(model_path=tmp_model))
            self.assertTrue(tmp_model.exists())
            res = ml_service.predict_stress(
                {"sleep_quality": 4, "social_support": 4},
                model_path=tmp_model,
            )
            self.assertEqual(res["source"], "random_forest")


class TestFlaskAPI(unittest.TestCase):
    def setUp(self) -> None:
        import app as app_module

        self.app_module = app_module
        self.orig_db = app_module.DB_PATH
        self.tmp_dir = tempfile.TemporaryDirectory()
        app_module.DB_PATH = Path(self.tmp_dir.name) / "test.db"
        app_module.init_auth_schema()
        self.client = app_module.app.test_client()

    def tearDown(self) -> None:
        self.app_module.DB_PATH = self.orig_db
        self.tmp_dir.cleanup()

    def test_endpoints_predict_checkin_and_feature_importance(self) -> None:
        payload = {
            "meme_mood": "calm",
            "binge_episodes": 1,
            "course_stress": 4,
            "relationship_status": "in_relationship",
            "substance_use": "never",
            "sleep_quality": 4,
            "social_support": 4,
            "financial_stress": 1,
            "physical_activity": "high",
            "diet_quality": "good",
            "semester_credit_load": 18,
            "cgpa": 3.7,
            "age": 20,
            "narrative_text": "feeling steady",
        }

        r_pred = self.client.post("/api/predict", json=payload)
        self.assertEqual(r_pred.status_code, 200)
        pred_data = r_pred.get_json()
        self.assertEqual(pred_data["source"], "random_forest")
        self.assertGreaterEqual(pred_data["final_score"], 0.0)
        self.assertLessEqual(pred_data["final_score"], 1.0)
        self.assertIn("top_contributing_factor", pred_data)
        self.assertIn("risk_level", pred_data)

        r_chk = self.client.post("/api/checkin", json=payload)
        self.assertEqual(r_chk.status_code, 201)
        chk_data = r_chk.get_json()
        self.assertEqual(chk_data["status"], "ok")
        self.assertEqual(chk_data["source"], "random_forest")
        self.assertAlmostEqual(chk_data["final_score"], pred_data["final_score"], places=4)

        r_fi = self.client.get("/api/feature-importance")
        self.assertEqual(r_fi.status_code, 200)
        fi_data = r_fi.get_json()
        self.assertEqual(len(fi_data), 17)
        self.assertEqual(
            [x["contribution"] for x in fi_data],
            sorted([x["contribution"] for x in fi_data], reverse=True),
        )


if __name__ == "__main__":
    unittest.main()
