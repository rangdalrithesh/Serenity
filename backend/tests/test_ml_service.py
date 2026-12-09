"""
Verification tests for Serenity ML pipeline, gating, fallback, and Flask API.

Run from repo root:
    pytest backend/tests -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.pipeline import Config, MentalHealthPredictor, split_raw_data  # noqa: E402
from services import ml_service  # noqa: E402


class TestMLService(unittest.TestCase):
    def setUp(self) -> None:
        ml_service.reset_model_cache()

    def _write_status(self, directory: str, usable: bool) -> Path:
        p = Path(directory) / "model_status.json"
        p.write_text(
            json.dumps({"usable": usable, "reason": f"test usable={usable}"}),
            encoding="utf-8",
        )
        return p

    def test_usable_false_routes_to_heuristic_and_scoring_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status_path = self._write_status(tmp, usable=False)
            payload = {
                "meme_mood": "spiky",
                "binge_episodes": 3,
                "course_stress": 7,
                "relationship_status": "single",
                "substance_use": "rarely",
                "sleep_quality": 2,
                "social_support": 3,
            }
            res = ml_service.predict_stress(payload, status_path=status_path)
            self.assertEqual(res["source"], "heuristic")
            self.assertGreaterEqual(res["final_score"], 0.0)
            self.assertLessEqual(res["final_score"], 1.0)
            self.assertIn(res["risk_level"], {"Low", "Moderate", "High", "Critical"})
            self.assertTrue(len(res["top_contributing_factor"]) > 0)

            fi = ml_service.get_feature_importance(status_path=status_path)
            self.assertEqual(len(fi), 7)
            self.assertTrue(all(item.get("kind") == "scoring_weights" for item in fi))
            self.assertAlmostEqual(sum(item["contribution"] for item in fi), 1.0, places=4)

    def test_usable_true_routes_to_random_forest_and_model_importance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status_path = self._write_status(tmp, usable=True)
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
            res = ml_service.predict_stress(payload, status_path=status_path)
            self.assertEqual(res["source"], "random_forest")
            self.assertGreaterEqual(res["final_score"], 0.0)
            self.assertLessEqual(res["final_score"], 1.0)
            self.assertIn(res["risk_level"], {"Low", "Moderate", "High", "Critical"})

            fi = ml_service.get_feature_importance(status_path=status_path)
            self.assertEqual(len(fi), 17)
            self.assertTrue(all(item.get("kind") == "model_importance" for item in fi))
            contributions = [item["contribution"] for item in fi]
            self.assertEqual(contributions, sorted(contributions, reverse=True))
            self.assertAlmostEqual(sum(contributions), 1.0, places=2)

    def test_scores_stay_in_unit_interval_for_extreme_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for usable in (False, True):
                status_path = self._write_status(tmp, usable=usable)
                for extreme in (
                    {
                        "meme_mood": "calm",
                        "binge_episodes": -5,
                        "course_stress": -10,
                        "relationship_status": "in_relationship",
                        "substance_use": "never",
                        "sleep_quality": 10,
                        "social_support": 10,
                    },
                    {
                        "meme_mood": "overwhelmed",
                        "binge_episodes": 99,
                        "course_stress": 99,
                        "relationship_status": "complicated",
                        "substance_use": "often",
                        "sleep_quality": 0,
                        "social_support": 0,
                        "financial_stress": 99,
                        "cgpa": -2.0,
                        "semester_credit_load": 99,
                    },
                ):
                    res = ml_service.predict_stress(extreme, status_path=status_path)
                    self.assertGreaterEqual(res["final_score"], 0.0)
                    self.assertLessEqual(res["final_score"], 1.0)

    def test_missing_model_and_missing_status_fall_back_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            usable_status = self._write_status(tmp, usable=True)
            missing_model = Path(tmp) / "missing_model.pkl"
            missing_status = Path(tmp) / "missing_status.json"

            res_missing_model = ml_service.predict_stress(
                {"course_stress": 8, "sleep_quality": 2},
                model_path=missing_model,
                status_path=usable_status,
            )
            self.assertEqual(res_missing_model["source"], "heuristic")
            self.assertGreaterEqual(res_missing_model["final_score"], 0.0)
            self.assertLessEqual(res_missing_model["final_score"], 1.0)

            res_missing_status = ml_service.predict_stress(
                {"course_stress": 8, "sleep_quality": 2},
                status_path=missing_status,
            )
            self.assertEqual(res_missing_status["source"], "heuristic")

            fi_fallback = ml_service.get_feature_importance(
                model_path=missing_model, status_path=usable_status
            )
            self.assertEqual(len(fi_fallback), 7)
            self.assertTrue(all(x["kind"] == "scoring_weights" for x in fi_fallback))

    def test_every_parameter_mapping_and_clamping(self) -> None:
        predictor = ml_service.get_model()
        self.assertIsNotNone(predictor)
        defaults = dict(predictor.processor.feature_defaults)

        for sq, expected in [(1, "Poor"), (2, "Poor"), (3, "Average"), (4, "Good"), (5, "Good")]:
            mapped = ml_service.map_checkin_to_features({"sleep_quality": sq}, defaults)
            self.assertEqual(mapped["Sleep_Quality"], expected)

        for ss, expected in [(1, "Low"), (2, "Low"), (3, "Moderate"), (4, "High"), (5, "High")]:
            mapped = ml_service.map_checkin_to_features({"social_support": ss}, defaults)
            self.assertEqual(mapped["Social_Support"], expected)

        for su, expected in [
            ("never", "Never"),
            ("rarely", "Occasionally"),
            ("sometimes", "Occasionally"),
            ("often", "Frequently"),
        ]:
            mapped = ml_service.map_checkin_to_features({"substance_use": su}, defaults)
            self.assertEqual(mapped["Substance_Use"], expected)

        for rs, expected in [
            ("single", "Single"),
            ("in_relationship", "In a Relationship"),
            ("married", "Married"),
            ("complicated", defaults["Relationship_Status"]),
            ("prefer_not", defaults["Relationship_Status"]),
        ]:
            mapped = ml_service.map_checkin_to_features({"relationship_status": rs}, defaults)
            self.assertEqual(mapped["Relationship_Status"], expected)

        # Single-row nominal encoding check via ColumnTransformer
        df_encoded = predictor.processor.preprocess_features(
            pd.DataFrame([ml_service.map_checkin_to_features({"relationship_status": "single"}, defaults)]),
            fit=False,
        )
        self.assertEqual(int(df_encoded.iloc[0]["Relationship_Status_Single"]), 1)
        self.assertEqual(int(df_encoded.iloc[0]["Relationship_Status_Married"]), 0)

    def test_imputers_fitted_on_training_split_only(self) -> None:
        # Build synthetic dataset where test/val rows pull full-data CGPA median away from train median
        rows = []
        for i in range(100):
            rows.append(
                {
                    "Age": 20 + (i % 5),
                    "Course": "Engineering",
                    "Gender": "Male",
                    "CGPA": 2.0 if i < 70 else 4.0,
                    "Stress_Level": 2,
                    "Depression_Score": 2,
                    "Anxiety_Score": 2,
                    "Sleep_Quality": "Average",
                    "Physical_Activity": "Moderate",
                    "Diet_Quality": "Average",
                    "Social_Support": "Moderate",
                    "Relationship_Status": "Single",
                    "Substance_Use": "Never",
                    "Counseling_Service_Use": "Never",
                    "Family_History": "No",
                    "Chronic_Illness": "No",
                    "Financial_Stress": 2,
                    "Extracurricular_Involvement": "Moderate",
                    "Semester_Credit_Load": 20,
                    "Residence_Type": "On-Campus",
                }
            )
        # Put extreme CGPA values specifically in rows that land in val/test splits
        df_syn = pd.DataFrame(rows)
        df_target = MentalHealthPredictor().processor.create_target_variable(df_syn)
        X_train_raw, X_val_raw, X_test_raw, _, _, _ = split_raw_data(df_target)

        # Force val+test CGPA to 4.0 and train CGPA to continuous spread around 2.5
        df_syn.loc[X_val_raw.index, "CGPA"] = 4.0
        df_syn.loc[X_test_raw.index, "CGPA"] = 4.0
        rng = np.random.default_rng(42)
        df_syn.loc[X_train_raw.index, "CGPA"] = np.linspace(2.0, 3.0, len(X_train_raw))
        # Also set one train NaN so imputer median matters
        df_syn.loc[X_train_raw.index[0], "CGPA"] = np.nan

        predictor = MentalHealthPredictor()
        predictor.train(df_syn, use_cross_validation=False)

        fitted_cgpa_median = float(
            predictor.processor.column_transformer.named_transformers_["numeric"].statistics_[1]
        )
        train_only_median = float(df_syn.loc[X_train_raw.index, "CGPA"].median())
        full_data_median = float(df_syn["CGPA"].median())

        self.assertNotAlmostEqual(train_only_median, full_data_median, places=3)
        self.assertAlmostEqual(fitted_cgpa_median, train_only_median, places=6)

    def test_ensure_model_exists_trains_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_model = Path(tmp) / "auto_trained.pkl"
            self.assertFalse(
                ml_service.ensure_model_exists(
                    model_path=tmp_model,
                    dataset_path=Path(tmp) / "missing.csv",
                )
            )
            self.assertTrue(ml_service.ensure_model_exists(model_path=tmp_model))
            self.assertTrue(tmp_model.exists())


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

    def test_endpoints_respect_model_status_and_preserve_shape(self) -> None:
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

        status = ml_service.get_model_status()
        expected_source = "random_forest" if status.get("usable") else "heuristic"
        expected_kind = "model_importance" if status.get("usable") else "scoring_weights"

        r_pred = self.client.post("/api/predict", json=payload)
        self.assertEqual(r_pred.status_code, 200)
        pred_data = r_pred.get_json()
        self.assertEqual(pred_data["source"], expected_source)
        self.assertGreaterEqual(pred_data["final_score"], 0.0)
        self.assertLessEqual(pred_data["final_score"], 1.0)
        self.assertIn("top_contributing_factor", pred_data)
        self.assertIn("risk_level", pred_data)

        r_chk = self.client.post("/api/checkin", json=payload)
        self.assertEqual(r_chk.status_code, 201)
        chk_data = r_chk.get_json()
        self.assertEqual(chk_data["status"], "ok")
        self.assertEqual(chk_data["source"], expected_source)
        self.assertAlmostEqual(chk_data["final_score"], pred_data["final_score"], places=4)

        r_fi = self.client.get("/api/feature-importance")
        self.assertEqual(r_fi.status_code, 200)
        fi_data = r_fi.get_json()
        self.assertTrue(len(fi_data) >= 7)
        self.assertEqual(fi_data[0]["kind"], expected_kind)
        self.assertEqual(
            [x["contribution"] for x in fi_data],
            sorted([x["contribution"] for x in fi_data], reverse=True),
        )


if __name__ == "__main__":
    unittest.main()
