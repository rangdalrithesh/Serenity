"""
Students Mental Health ML Pipeline
==================================

Core preprocessing, training, evaluation, and serialization classes for the
Serenity student mental health RandomForestRegressor model.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class Config:
    """Configuration for Students Mental Health ML Pipeline."""

    MODEL_VERSION = "StudentMH_v1.0.0"
    RANDOM_STATE = 42

    # Data split
    VAL_SIZE = 0.15
    TEST_SIZE = 0.15
    CV_FOLDS = 5

    # Model parameters
    RF_N_ESTIMATORS = 150
    RF_MAX_DEPTH = 15
    RF_MIN_SAMPLES_SPLIT = 10

    # Numeric features (medians stored as defaults)
    NUMERIC_FEATURES = ["Age", "CGPA", "Semester_Credit_Load", "Financial_Stress"]

    # Ordinal encodings (explicitly defined for interpretability)
    ORDINAL_MAPPINGS = {
        "Sleep_Quality": ["Poor", "Average", "Good"],
        "Physical_Activity": ["Low", "Moderate", "High"],
        "Diet_Quality": ["Poor", "Average", "Good"],
        "Social_Support": ["Low", "Moderate", "High"],
        "Substance_Use": ["Never", "Occasionally", "Frequently"],
        "Counseling_Service_Use": ["Never", "Occasionally", "Frequently"],
        "Extracurricular_Involvement": ["Low", "Moderate", "High"],
    }

    # Nominal encodings (no inherent order)
    NOMINAL_FEATURES = ["Course", "Gender", "Relationship_Status", "Residence_Type"]

    # Binary encodings
    BINARY_MAPPINGS = {
        "Family_History": {"No": 0, "Yes": 1},
        "Chronic_Illness": {"No": 0, "Yes": 1},
    }

    # Risk thresholds for classification
    RISK_THRESHOLDS = {
        "Low": (0.0, 0.3),
        "Moderate": (0.3, 0.6),
        "High": (0.6, 0.8),
        "Critical": (0.8, 1.0),
    }

    # File paths relative to backend/ml and repo root
    ML_DIR = Path(__file__).resolve().parent
    REPO_ROOT = ML_DIR.parent.parent
    MODEL_SAVE_PATH = str(ML_DIR / "student_mh_model.pkl")
    DATASET_PATH = str(REPO_ROOT / "students_mental_health_survey.csv")
    DATABASE_PATH = str(REPO_ROOT / "students_mental_health.db")


class DataProcessor:
    """Handle all data loading, defaults tracking, and feature preprocessing."""

    def __init__(self):
        self.ordinal_encoders: Dict[str, OrdinalEncoder] = {}
        self.nominal_encoder = None
        self.nominal_columns: List[str] = []
        self.feature_defaults: Dict[str, Any] = {}
        self.is_fitted = False

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """Load student mental health survey CSV."""
        df = pd.read_csv(filepath)
        print(f"✓ Loaded {len(df)} records from CSV")
        return df

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite 0-1 mental health risk score from stress, depression, anxiety."""
        df = df.copy()
        stress_norm = df["Stress_Level"] / 5.0
        depression_norm = df["Depression_Score"] / 5.0
        anxiety_norm = df["Anxiety_Score"] / 5.0

        df["Mental_Health_Risk"] = (
            0.30 * stress_norm + 0.40 * depression_norm + 0.30 * anxiety_norm
        ).clip(0, 1)
        return df

    def _compute_feature_defaults(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Compute training-set medians (numeric) and modes (categorical)."""
        defaults: Dict[str, Any] = {}
        for col in Config.NUMERIC_FEATURES:
            if col in df.columns:
                defaults[col] = float(df[col].median())

        categorical_cols = (
            list(Config.ORDINAL_MAPPINGS.keys())
            + list(Config.NOMINAL_FEATURES)
            + list(Config.BINARY_MAPPINGS.keys())
        )
        for col in categorical_cols:
            if col in df.columns:
                mode_series = df[col].mode(dropna=True)
                if not mode_series.empty:
                    defaults[col] = str(mode_series.iloc[0])
        return defaults

    def _handle_missing_values(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Fill missing or absent columns using training-set medians/modes."""
        df = df.copy()
        if fit:
            self.feature_defaults = self._compute_feature_defaults(df)

        for col, default_val in self.feature_defaults.items():
            if col not in df.columns:
                df[col] = default_val
            else:
                df[col] = df[col].fillna(default_val)

        # Fallback guards if called without prior feature_defaults
        if "CGPA" in df.columns and df["CGPA"].isna().any():
            df["CGPA"] = df["CGPA"].fillna(float(df["CGPA"].median()))
        if "Substance_Use" in df.columns and df["Substance_Use"].isna().any():
            df["Substance_Use"] = df["Substance_Use"].fillna("Never")
        if "Relationship_Status" in df.columns and df["Relationship_Status"].isna().any():
            mode_val = df["Relationship_Status"].mode(dropna=True)
            df["Relationship_Status"] = df["Relationship_Status"].fillna(
                mode_val.iloc[0] if not mode_val.empty else "Single"
            )
        return df

    def preprocess_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Preprocess numeric, ordinal, nominal, and binary features."""
        df = self._handle_missing_values(df, fit=fit)

        # 1. Encode ordinal variables
        for feature, categories in Config.ORDINAL_MAPPINGS.items():
            if feature in df.columns:
                if fit:
                    encoder = OrdinalEncoder(
                        categories=[categories],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    )
                    df[[f"{feature}_encoded"]] = encoder.fit_transform(df[[feature]])
                    self.ordinal_encoders[feature] = encoder
                else:
                    encoder = self.ordinal_encoders[feature]
                    df[[f"{feature}_encoded"]] = encoder.transform(df[[feature]])

        # 2. Encode nominal variables (one-hot matching training dummy columns)
        if fit:
            df_encoded = pd.get_dummies(
                df,
                columns=Config.NOMINAL_FEATURES,
                prefix=Config.NOMINAL_FEATURES,
                drop_first=True,
                dtype=int,
            )
            self.nominal_columns = [
                col
                for col in df_encoded.columns
                if any(col.startswith(f"{feat}_") for feat in Config.NOMINAL_FEATURES)
            ]
            df = df_encoded
        else:
            # Build exact training dummy columns explicitly so single-row inference
            # never suffers from drop_first=True dropping the only category present.
            df_encoded = df.copy()
            for col in self.nominal_columns:
                matched_feat = next(
                    (f for f in Config.NOMINAL_FEATURES if col.startswith(f"{f}_")),
                    None,
                )
                if matched_feat is not None:
                    category = col[len(matched_feat) + 1 :]
                    df_encoded[col] = (
                        df_encoded[matched_feat].astype(str) == category
                    ).astype(int)
                else:
                    df_encoded[col] = 0
            cols_to_drop = [c for c in Config.NOMINAL_FEATURES if c in df_encoded.columns]
            if cols_to_drop:
                df_encoded = df_encoded.drop(columns=cols_to_drop)
            df = df_encoded

        # 3. Encode binary variables
        for feature, mapping in Config.BINARY_MAPPINGS.items():
            if feature in df.columns:
                default_code = mapping.get(self.feature_defaults.get(feature, "No"), 0)
                df[f"{feature}_encoded"] = df[feature].map(mapping).fillna(default_code)

        if fit:
            self.is_fitted = True

        return df

    def get_feature_columns(self) -> List[str]:
        """Get ordered list of feature columns for modeling."""
        feature_cols = [
            "Age",
            "CGPA",
            "Semester_Credit_Load",
            "Financial_Stress",
            "Sleep_Quality_encoded",
            "Physical_Activity_encoded",
            "Diet_Quality_encoded",
            "Social_Support_encoded",
            "Substance_Use_encoded",
            "Counseling_Service_Use_encoded",
            "Extracurricular_Involvement_encoded",
            "Family_History_encoded",
            "Chronic_Illness_encoded",
        ]
        if self.nominal_columns:
            feature_cols.extend(self.nominal_columns)
        return feature_cols


class MentalHealthPredictor:
    """Predict student mental health risk using RandomForestRegressor."""

    def __init__(self):
        self.regressor = RandomForestRegressor(
            n_estimators=Config.RF_N_ESTIMATORS,
            max_depth=Config.RF_MAX_DEPTH,
            min_samples_split=Config.RF_MIN_SAMPLES_SPLIT,
            random_state=Config.RANDOM_STATE,
            n_jobs=-1,
        )
        self.processor = DataProcessor()
        self.feature_columns: List[str] | None = None
        self.is_trained = False
        self.shap_explainer = None

    def train(self, df: pd.DataFrame, use_cross_validation: bool = True) -> Dict[str, Any]:
        """Train the model on survey dataframe and return train/val/test metrics."""
        print("\n" + "=" * 70)
        print("TRAINING MENTAL HEALTH RISK PREDICTOR")
        print("=" * 70)

        df = self.processor.create_target_variable(df)
        print("✓ Created composite mental health risk score")

        df_processed = self.processor.preprocess_features(df, fit=True)
        print("✓ Preprocessed features")

        self.feature_columns = self.processor.get_feature_columns()
        available_cols = [col for col in self.feature_columns if col in df_processed.columns]
        self.feature_columns = available_cols
        print(f"✓ Using {len(available_cols)} features")

        X = df_processed[available_cols].values
        y = df["Mental_Health_Risk"].values

        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=Config.VAL_SIZE / (1 - Config.TEST_SIZE),
            random_state=Config.RANDOM_STATE,
        )

        print("\nData Split:")
        print(f"  Training:   {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
        print(f"  Test:       {len(X_test)} samples")

        print(f"\nTraining RandomForest with {Config.RF_N_ESTIMATORS} trees...")
        self.regressor.fit(X_train, y_train)
        self.is_trained = True
        print("✓ Training complete")

        cv_scores = None
        if use_cross_validation:
            print(f"\nRunning {Config.CV_FOLDS}-fold cross-validation...")
            kfold = KFold(
                n_splits=Config.CV_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE
            )
            cv_scores = cross_val_score(
                self.regressor,
                X_train,
                y_train,
                cv=kfold,
                scoring="neg_mean_absolute_error",
            )
            print(f"  CV MAE: {-cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        y_train_pred = self.regressor.predict(X_train)
        y_val_pred = self.regressor.predict(X_val)
        y_test_pred = self.regressor.predict(X_test)

        metrics: Dict[str, Any] = {
            "train_mae": float(mean_absolute_error(y_train, y_train_pred)),
            "train_r2": float(r2_score(y_train, y_train_pred)),
            "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            "val_mae": float(mean_absolute_error(y_val, y_val_pred)),
            "val_r2": float(r2_score(y_val, y_val_pred)),
            "val_rmse": float(np.sqrt(mean_squared_error(y_val, y_val_pred))),
            "test_mae": float(mean_absolute_error(y_test, y_test_pred)),
            "test_r2": float(r2_score(y_test, y_test_pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
            "cv_mae_mean": float(-cv_scores.mean()) if cv_scores is not None else None,
            "cv_mae_std": float(cv_scores.std()) if cv_scores is not None else None,
            "X_test": X_test,
            "y_test": y_test,
            "available_columns": available_cols,
        }

        if SHAP_AVAILABLE:
            print("\nInitializing SHAP explainer...")
            self.shap_explainer = shap.TreeExplainer(self.regressor)
            print("✓ SHAP explainer ready")

        return metrics

    def predict(self, df: pd.DataFrame, return_shap: bool = False) -> List[Dict[str, Any]]:
        """Predict mental health risk for one or more student records."""
        if not self.is_trained or self.feature_columns is None:
            raise ValueError("Model must be trained before prediction")

        df_processed = self.processor.preprocess_features(df, fit=False)
        available_cols = [col for col in self.feature_columns if col in df_processed.columns]
        X = df_processed[available_cols].values

        risk_scores = np.clip(self.regressor.predict(X), 0, 1)
        feature_importance = self.get_feature_importance(available_cols)

        shap_values = None
        if return_shap and SHAP_AVAILABLE and self.shap_explainer:
            shap_values = self.shap_explainer.shap_values(X)

        results = []
        for i in range(len(X)):
            risk_level = self._categorize_risk(float(risk_scores[i]))
            top_factor = self._identify_top_factor(
                df.iloc[i] if i < len(df) else None, feature_importance
            )
            result: Dict[str, Any] = {
                "mental_health_risk_score": float(risk_scores[i]),
                "risk_level": risk_level,
                "top_risk_factor": top_factor,
                "feature_importance": feature_importance,
                "model_version": Config.MODEL_VERSION,
                "prediction_timestamp": datetime.now().isoformat(),
            }
            if shap_values is not None:
                result["shap_values"] = {
                    available_cols[j]: float(shap_values[i, j])
                    for j in range(len(available_cols))
                }
            results.append(result)
        return results

    def _categorize_risk(self, score: float) -> str:
        """Categorize risk score into Low/Moderate/High/Critical."""
        for level, (low, high) in Config.RISK_THRESHOLDS.items():
            if low <= score < high:
                return level
        return "Critical"

    def _identify_top_factor(
        self, student_row: pd.Series | None, importance: Dict[str, float]
    ) -> str:
        """Identify primary risk factor for a student row."""
        if student_row is None:
            return list(importance.keys())[0]

        factors = []
        if "Sleep_Quality" in student_row and student_row["Sleep_Quality"] == "Poor":
            factors.append(("poor_sleep", 0.85))
        if "Financial_Stress" in student_row and float(student_row["Financial_Stress"]) >= 4:
            factors.append(("financial_stress", 0.80))
        if "Social_Support" in student_row and student_row["Social_Support"] == "Low":
            factors.append(("low_social_support", 0.75))
        if (
            "Counseling_Service_Use" in student_row
            and student_row["Counseling_Service_Use"] == "Never"
            and "Stress_Level" in student_row
            and float(student_row["Stress_Level"]) >= 3
        ):
            factors.append(("no_counseling_high_stress", 0.70))
        if "Physical_Activity" in student_row and student_row["Physical_Activity"] == "Low":
            factors.append(("low_physical_activity", 0.65))
        if (
            "Semester_Credit_Load" in student_row
            and float(student_row["Semester_Credit_Load"]) >= 25
        ):
            factors.append(("academic_overload", 0.70))

        if factors:
            return max(factors, key=lambda x: x[1])[0]
        return list(importance.keys())[0]

    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """Return sorted per-feature importances from the trained regressor."""
        importances = self.regressor.feature_importances_
        importance_dict = {
            name: float(val) for name, val in zip(feature_names, importances)
        }
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))

    def save(self, filepath: str | None = None, compress: int = 3) -> Path:
        """Save trained model, processor, defaults, and metadata to disk."""
        target_path = Path(filepath or Config.MODEL_SAVE_PATH)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            "regressor": self.regressor,
            "processor": self.processor,
            "feature_columns": self.feature_columns,
            "feature_defaults": self.processor.feature_defaults,
            "config": {
                "version": Config.MODEL_VERSION,
                "random_state": Config.RANDOM_STATE,
            },
        }
        joblib.dump(model_data, target_path, compress=compress)
        print(f"\n✓ Model saved to {target_path}")
        return target_path

    @classmethod
    def load(cls, filepath: str | None = None) -> "MentalHealthPredictor":
        """Load trained model artifact from disk."""
        target_path = Path(filepath or Config.MODEL_SAVE_PATH)
        model_data = joblib.load(target_path)

        predictor = cls()
        predictor.regressor = model_data["regressor"]
        predictor.processor = model_data["processor"]
        predictor.feature_columns = model_data["feature_columns"]
        if not getattr(predictor.processor, "feature_defaults", None):
            predictor.processor.feature_defaults = model_data.get("feature_defaults", {})
        predictor.is_trained = True

        if SHAP_AVAILABLE:
            predictor.shap_explainer = shap.TreeExplainer(predictor.regressor)

        return predictor


def print_evaluation_report(metrics: Dict[str, Any]) -> None:
    """Print train/val/test evaluation metrics."""
    print("\n" + "=" * 70)
    print("MENTAL HEALTH RISK PREDICTOR - EVALUATION REPORT")
    print("=" * 70)
    print(f"Model Version: {Config.MODEL_VERSION}")
    print("Dataset: Students Mental Health Survey")
    print("=" * 70)

    print("\nTRAINING METRICS:")
    print(f"  MAE:  {metrics['train_mae']:.4f}")
    print(f"  R²:   {metrics['train_r2']:.4f}")
    print(f"  RMSE: {metrics['train_rmse']:.4f}")

    print("\nVALIDATION METRICS:")
    print(f"  MAE:  {metrics['val_mae']:.4f}")
    print(f"  R²:   {metrics['val_r2']:.4f}")
    print(f"  RMSE: {metrics['val_rmse']:.4f}")

    if metrics.get("cv_mae_mean") is not None:
        print(f"\nCROSS-VALIDATION ({Config.CV_FOLDS}-fold):")
        print(
            f"  MAE: {metrics['cv_mae_mean']:.4f} (+/- {metrics['cv_mae_std']:.4f})"
        )

    print("\nTEST METRICS (Final Evaluation):")
    print(f"  MAE:  {metrics['test_mae']:.4f}")
    print(f"  R²:   {metrics['test_r2']:.4f}")
    print(f"  RMSE: {metrics['test_rmse']:.4f}")
    print("=" * 70)
