"""
ML inference service for Serenity.

Lazily loads the trained RandomForestRegressor artifact from backend/ml/,
maps check-in payloads to survey features (filling uncollected columns with
training-set medians/modes), and falls back to the heuristic formula if the
model file is missing or inference fails.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.pipeline import Config, MentalHealthPredictor  # noqa: E402

MODEL_PATH = BACKEND_DIR / "ml" / "student_mh_model.pkl"
STATUS_PATH = BACKEND_DIR / "ml" / "model_status.json"

_predictor: Optional[MentalHealthPredictor] = None
_load_attempted = False

FEATURE_LABELS: Dict[str, str] = {
    "CGPA": "CGPA / academic standing",
    "Age": "Age",
    "Semester_Credit_Load": "Semester credit load",
    "Financial_Stress": "Financial stress",
    "Physical_Activity_encoded": "Physical activity",
    "Diet_Quality_encoded": "Diet quality",
    "Extracurricular_Involvement_encoded": "Extracurriculars",
    "Social_Support_encoded": "Social support",
    "Counseling_Service_Use_encoded": "Counseling use",
    "Sleep_Quality_encoded": "Sleep quality",
    "Substance_Use_encoded": "Substance use",
    "Family_History_encoded": "Family history",
    "Chronic_Illness_encoded": "Chronic illness",
    "Course": "Course / major",
    "Gender": "Gender",
    "Relationship_Status": "Relationship status",
    "Residence_Type": "Residence type",
}

# Author-chosen heuristic weights (sum = 1.00).
# IMPORTANT: These weights are subjective design choices and are NOT clinically validated.
# They are used whenever model_status.json marks the trained ML model as usable=False.
HEURISTIC_WEIGHTS: Dict[str, Dict[str, Any]] = {
    "course_stress": {
        "weight": 0.28,
        "label": "Course / academics",
        "factor_name": "Course + academic load",
        "rationale": "Academic workload and deadlines are the most frequent student stressor tracked in check-ins.",
    },
    "binge_episodes": {
        "weight": 0.22,
        "label": "Binge / control",
        "factor_name": "Binge / loss-of-control moments",
        "rationale": "Self-reported loss-of-control eating episodes serve as a direct behavioral distress signal.",
    },
    "meme_mood": {
        "weight": 0.15,
        "label": "Emotional tone",
        "factor_name": "Overall emotional tone",
        "rationale": "Immediate affective check-in ('vibe check') captures day-to-day mood shifts.",
    },
    "relationship_status": {
        "weight": 0.12,
        "label": "Relationship / connection",
        "factor_name": "Relationship / connection",
        "rationale": "Interpersonal strain (such as 'complicated' status) adds moderate relational stress.",
    },
    "substance_use": {
        "weight": 0.10,
        "label": "Substance use",
        "factor_name": "Substance use patterns",
        "rationale": "Frequent coping via alcohol or substances indicates elevated coping strain.",
    },
    "sleep_quality": {
        "weight": 0.08,
        "label": "Sleep quality",
        "factor_name": "Sleep quality",
        "rationale": "Poor sleep reduces resilience and correlates with higher perceived daily stress.",
    },
    "social_support": {
        "weight": 0.05,
        "label": "Social support",
        "factor_name": "Social support",
        "rationale": "Low perceived social support modestly compounds strain when other stressors are elevated.",
    },
}

HEURISTIC_FEATURE_IMPORTANCE: List[Dict[str, Any]] = sorted(
    [
        {"factor": cfg["label"], "contribution": cfg["weight"]}
        for cfg in HEURISTIC_WEIGHTS.values()
    ],
    key=lambda x: x["contribution"],
    reverse=True,
)


def reset_model_cache() -> None:
    """Reset cached model state (primarily for tests)."""
    global _predictor, _load_attempted
    _predictor = None
    _load_attempted = False


def get_model_status(status_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read model_status.json verdict; defaults to usable=False if missing or invalid."""
    target_path = Path(status_path) if status_path is not None else STATUS_PATH
    if not target_path.exists():
        return {
            "usable": False,
            "reason": f"Status file not found at {target_path}; using heuristic fallback.",
        }
    try:
        data = json.loads(target_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "usable" not in data:
            return {
                "usable": False,
                "reason": f"Malformed status file at {target_path}; using heuristic fallback.",
            }
        return data
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to read model status from %s (%s).", target_path, exc)
        return {
            "usable": False,
            "reason": f"Error reading status file ({exc}); using heuristic fallback.",
        }


def ensure_model_exists(
    model_path: Optional[Path] = None,
    dataset_path: Optional[Path] = None,
) -> bool:
    """
    Train and save the model artifact if missing and the survey CSV is present.

    Useful on platforms like Render where a dashboard buildCommand may only run
    `pip install -r backend/requirements.txt` without executing train_model.py.
    """
    target_model = Path(model_path) if model_path is not None else MODEL_PATH
    if target_model.exists():
        return True

    target_csv = Path(dataset_path) if dataset_path is not None else Path(Config.DATASET_PATH)
    if not target_csv.exists():
        logger.warning(
            "Model %s and dataset %s not found; heuristic fallback will be used.",
            target_model,
            target_csv,
        )
        return False

    try:
        logger.info("Model artifact missing at %s; training from %s...", target_model, target_csv)
        predictor = MentalHealthPredictor()
        df = predictor.processor.load_csv(str(target_csv))
        predictor.train(df, use_cross_validation=False)
        predictor.save(str(target_model), compress=3)
        reset_model_cache()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Auto-training on startup failed (%s); heuristic fallback will be used.", exc)
        return False


def get_model(model_path: Optional[Path] = None) -> Optional[MentalHealthPredictor]:
    """Lazily load and cache the trained MentalHealthPredictor."""
    global _predictor, _load_attempted
    target_path = Path(model_path) if model_path is not None else MODEL_PATH

    if model_path is None and _load_attempted:
        return _predictor

    if model_path is None:
        _load_attempted = True

    if not target_path.exists():
        logger.warning(
            "ML model artifact not found at %s; falling back to heuristic scoring.",
            target_path,
        )
        return None

    try:
        loaded = MentalHealthPredictor.load(str(target_path))
        if model_path is None:
            _predictor = loaded
        return loaded
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to load ML model from %s (%s); falling back to heuristic scoring.",
            target_path,
            exc,
        )
        return None


def categorize_risk(score: float) -> str:
    """Map a 0-1 score to Low / Moderate / High / Critical."""
    for level, (low, high) in Config.RISK_THRESHOLDS.items():
        if low <= score < high:
            return level
    return "Critical"


def _safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def compute_heuristic_score(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Heuristic 0-1 stress score and top factor used as fallback."""
    binge_episodes = _safe_int(payload.get("binge_episodes"), 0) or 0
    course_stress = _safe_int(payload.get("course_stress"), 0) or 0
    meme_mood = str(payload.get("meme_mood") or "").strip().lower()
    relationship_status = str(payload.get("relationship_status") or "").strip().lower()
    substance_use = str(payload.get("substance_use") or "").strip().lower()
    sleep_quality = _safe_int(payload.get("sleep_quality"), 3) or 3
    social_support = _safe_int(payload.get("social_support"), 3) or 3

    binge_norm = max(0, min(10, binge_episodes)) / 10.0
    course_norm = max(0, min(10, course_stress)) / 10.0
    mood_weight = {
        "calm": 0.20,
        "soft": 0.25,
        "spiky": 0.55,
        "overwhelmed": 0.80,
    }.get(meme_mood, 0.40)

    rel_weight = {
        "single": 0.20,
        "in_relationship": 0.15,
        "complicated": 0.50,
        "prefer_not": 0.25,
    }.get(relationship_status, 0.25)

    substance_weight = {
        "never": 0.10,
        "rarely": 0.20,
        "sometimes": 0.45,
        "often": 0.70,
    }.get(substance_use, 0.25)

    sleep_val = max(1, min(5, sleep_quality))
    sleep_weight = 0.1 + (5 - sleep_val) * 0.15

    social_val = max(1, min(5, social_support))
    social_weight = 0.1 + (5 - social_val) * 0.1

    score = (
        HEURISTIC_WEIGHTS["course_stress"]["weight"] * course_norm
        + HEURISTIC_WEIGHTS["binge_episodes"]["weight"] * binge_norm
        + HEURISTIC_WEIGHTS["meme_mood"]["weight"] * mood_weight
        + HEURISTIC_WEIGHTS["relationship_status"]["weight"] * rel_weight
        + HEURISTIC_WEIGHTS["substance_use"]["weight"] * substance_weight
        + HEURISTIC_WEIGHTS["sleep_quality"]["weight"] * sleep_weight
        + HEURISTIC_WEIGHTS["social_support"]["weight"] * social_weight
    )
    score = max(0.0, min(1.0, float(score)))

    factors = [
        (course_norm, HEURISTIC_WEIGHTS["course_stress"]["factor_name"]),
        (binge_norm, HEURISTIC_WEIGHTS["binge_episodes"]["factor_name"]),
        (mood_weight, HEURISTIC_WEIGHTS["meme_mood"]["factor_name"]),
        (rel_weight, HEURISTIC_WEIGHTS["relationship_status"]["factor_name"]),
        (substance_weight, HEURISTIC_WEIGHTS["substance_use"]["factor_name"]),
        (sleep_weight, HEURISTIC_WEIGHTS["sleep_quality"]["factor_name"]),
        (social_weight, HEURISTIC_WEIGHTS["social_support"]["factor_name"]),
    ]
    top_factor = max(factors, key=lambda x: x[0])[1]

    return {
        "final_score": round(score, 4),
        "top_contributing_factor": top_factor,
        "risk_level": categorize_risk(score),
        "source": "heuristic",
    }


def map_checkin_to_features(
    payload: Dict[str, Any], defaults: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Map Serenity check-in inputs to the 17 raw survey features expected by the model.

    Uncollected features fall back to training-set medians/modes stored in `defaults`.
    `course_stress` and `binge_episodes` are intentionally NOT aliased onto unrelated
    survey columns such as `Financial_Stress` or `Semester_Credit_Load`.
    """
    row: Dict[str, Any] = dict(defaults)

    # Sleep quality (1-5 -> Poor / Average / Good)
    sleep_val = _safe_int(payload.get("sleep_quality"))
    if sleep_val is not None:
        sleep_clamped = max(1, min(5, sleep_val))
        if sleep_clamped <= 2:
            row["Sleep_Quality"] = "Poor"
        elif sleep_clamped == 3:
            row["Sleep_Quality"] = "Average"
        else:
            row["Sleep_Quality"] = "Good"

    # Social support (1-5 -> Low / Moderate / High)
    social_val = _safe_int(payload.get("social_support"))
    if social_val is not None:
        social_clamped = max(1, min(5, social_val))
        if social_clamped <= 2:
            row["Social_Support"] = "Low"
        elif social_clamped == 3:
            row["Social_Support"] = "Moderate"
        else:
            row["Social_Support"] = "High"

    # Substance use (never / rarely / sometimes / often -> Never / Occasionally / Frequently)
    substance_raw = str(payload.get("substance_use") or "").strip().lower()
    substance_map = {
        "never": "Never",
        "rarely": "Occasionally",
        "sometimes": "Occasionally",
        "often": "Frequently",
    }
    if substance_raw in substance_map:
        row["Substance_Use"] = substance_map[substance_raw]

    # Relationship status (single / in_relationship / married / complicated / prefer_not)
    rel_raw = str(payload.get("relationship_status") or "").strip().lower()
    rel_map = {
        "single": "Single",
        "in_relationship": "In a Relationship",
        "married": "Married",
    }
    if rel_raw in rel_map:
        row["Relationship_Status"] = rel_map[rel_raw]
    elif rel_raw in {"complicated", "prefer_not"}:
        # Dataset only has Single / In a Relationship / Married; fall back to mode ('Single')
        row["Relationship_Status"] = defaults.get("Relationship_Status", "Single")

    # Optional high-signal check-in fields (added with user approval)
    fin_stress = _safe_float(payload.get("financial_stress"))
    if fin_stress is not None:
        row["Financial_Stress"] = max(0.0, min(5.0, fin_stress))

    phys_raw = str(payload.get("physical_activity") or "").strip().lower()
    if phys_raw in {"low", "moderate", "high"}:
        row["Physical_Activity"] = phys_raw.title()

    diet_raw = str(payload.get("diet_quality") or "").strip().lower()
    if diet_raw in {"poor", "average", "good"}:
        row["Diet_Quality"] = diet_raw.title()

    credits_val = _safe_float(payload.get("semester_credit_load"))
    if credits_val is not None:
        row["Semester_Credit_Load"] = max(1.0, min(35.0, credits_val))

    cgpa_val = _safe_float(payload.get("cgpa"))
    if cgpa_val is not None:
        row["CGPA"] = max(0.0, min(4.0, cgpa_val))

    age_val = _safe_float(payload.get("age"))
    if age_val is not None:
        row["Age"] = max(16.0, min(60.0, age_val))

    return row


def _aggregate_feature_importances(
    predictor: MentalHealthPredictor,
) -> List[Dict[str, Any]]:
    """Sum RandomForest importances across one-hot columns into readable groups."""
    if not predictor.feature_columns:
        return list(HEURISTIC_FEATURE_IMPORTANCE)

    grouped: Dict[str, float] = {}
    for col, imp in zip(
        predictor.feature_columns, predictor.regressor.feature_importances_
    ):
        matched_nominal = next(
            (feat for feat in Config.NOMINAL_FEATURES if col.startswith(f"{feat}_")),
            None,
        )
        group_key = matched_nominal if matched_nominal is not None else col
        label = FEATURE_LABELS.get(group_key, group_key.replace("_", " ").title())
        grouped[label] = grouped.get(label, 0.0) + float(imp)

    sorted_items = sorted(grouped.items(), key=lambda x: x[1], reverse=True)
    return [
        {
            "factor": label,
            "contribution": round(value, 4),
            "kind": "model_importance",
        }
        for label, value in sorted_items
    ]


def get_feature_importance(
    model_path: Optional[Path] = None,
    status_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Return grouped model feature importances when usable=True, or heuristic
    scoring weights with kind='scoring_weights' when usable=False or unavailable.
    """
    status = get_model_status(status_path)
    if not bool(status.get("usable", False)):
        return [
            {**item, "kind": "scoring_weights"}
            for item in HEURISTIC_FEATURE_IMPORTANCE
        ]

    predictor = get_model(model_path)
    if predictor is None:
        return [
            {**item, "kind": "scoring_weights"}
            for item in HEURISTIC_FEATURE_IMPORTANCE
        ]
    try:
        return _aggregate_feature_importances(predictor)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to compute model feature importance (%s).", exc)
        return [
            {**item, "kind": "scoring_weights"}
            for item in HEURISTIC_FEATURE_IMPORTANCE
        ]


def _select_top_contributing_factor(
    mapped_row: Dict[str, Any], grouped_importance: List[Dict[str, Any]]
) -> str:
    """
    Pick a human-readable top factor combining elevated input risk with model weights.
    """
    imp_lookup = {item["factor"]: item["contribution"] for item in grouped_importance}

    risk_signals: List[tuple[float, str]] = []

    sleep_risk = {"Poor": 1.0, "Average": 0.45, "Good": 0.0}.get(
        str(mapped_row.get("Sleep_Quality")), 0.0
    )
    if sleep_risk > 0:
        risk_signals.append(
            (sleep_risk * max(0.03, imp_lookup.get("Sleep quality", 0.03)), "Sleep quality")
        )

    fin_val = float(mapped_row.get("Financial_Stress", 0.0))
    if fin_val >= 3.0:
        risk_signals.append(
            ((fin_val / 5.0) * max(0.05, imp_lookup.get("Financial stress", 0.07)), "Financial stress")
        )

    social_risk = {"Low": 1.0, "Moderate": 0.4, "High": 0.0}.get(
        str(mapped_row.get("Social_Support")), 0.0
    )
    if social_risk > 0:
        risk_signals.append(
            (social_risk * max(0.03, imp_lookup.get("Social support", 0.04)), "Social support")
        )

    phys_risk = {"Low": 1.0, "Moderate": 0.35, "High": 0.0}.get(
        str(mapped_row.get("Physical_Activity")), 0.0
    )
    if phys_risk > 0:
        risk_signals.append(
            (phys_risk * max(0.03, imp_lookup.get("Physical activity", 0.04)), "Physical activity")
        )

    diet_risk = {"Poor": 1.0, "Average": 0.35, "Good": 0.0}.get(
        str(mapped_row.get("Diet_Quality")), 0.0
    )
    if diet_risk > 0:
        risk_signals.append(
            (diet_risk * max(0.03, imp_lookup.get("Diet quality", 0.04)), "Diet quality")
        )

    sub_risk = {"Frequently": 1.0, "Occasionally": 0.45, "Never": 0.0}.get(
        str(mapped_row.get("Substance_Use")), 0.0
    )
    if sub_risk > 0:
        risk_signals.append(
            (sub_risk * max(0.02, imp_lookup.get("Substance use", 0.03)), "Substance use")
        )

    credit_val = float(mapped_row.get("Semester_Credit_Load", 22.0))
    if credit_val >= 25.0:
        risk_signals.append(
            (
                min(1.0, credit_val / 29.0)
                * max(0.08, imp_lookup.get("Semester credit load", 0.12)),
                "Semester credit load",
            )
        )

    cgpa_val = float(mapped_row.get("CGPA", 3.5))
    if cgpa_val < 3.0:
        risk_signals.append(
            (
                min(1.0, (4.0 - cgpa_val) / 2.0)
                * max(0.10, imp_lookup.get("CGPA / academic standing", 0.20)),
                "CGPA / academic standing",
            )
        )

    if risk_signals:
        return max(risk_signals, key=lambda x: x[0])[1]

    if grouped_importance:
        return grouped_importance[0]["factor"]
    return "Sleep quality"


def predict_stress(
    checkin_payload: Dict[str, Any],
    model_path: Optional[Path] = None,
    status_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Predict student stress/mental-health risk score (0-1) from a check-in payload.

    Routes to the trained RandomForestRegressor ONLY when model_status.json marks
    usable=True and the artifact loads cleanly; otherwise uses the transparent
    weighted heuristic (source='heuristic').
    """
    payload = checkin_payload or {}
    status = get_model_status(status_path)
    if not bool(status.get("usable", False)):
        logger.info(
            "Trained model gated off (%s); using weighted heuristic.",
            status.get("reason", "usable=false"),
        )
        return compute_heuristic_score(payload)

    predictor = get_model(model_path)
    if predictor is None:
        return compute_heuristic_score(payload)

    try:
        defaults = dict(getattr(predictor.processor, "feature_defaults", {}) or {})
        mapped_row = map_checkin_to_features(payload, defaults)
        df_input = pd.DataFrame([mapped_row])
        pred = predictor.predict(df_input, return_shap=False)[0]
        score = max(0.0, min(1.0, float(pred["mental_health_risk_score"])))
        grouped_importance = _aggregate_feature_importances(predictor)
        top_factor = _select_top_contributing_factor(mapped_row, grouped_importance)
        return {
            "final_score": round(score, 4),
            "top_contributing_factor": top_factor,
            "risk_level": categorize_risk(score),
            "source": "random_forest",
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "ML prediction failed (%s); falling back to heuristic scoring.", exc
        )
        return compute_heuristic_score(payload)
