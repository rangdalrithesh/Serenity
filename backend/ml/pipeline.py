"""
Students Mental Health ML Pipeline
==================================

Core preprocessing, leak-free train/val/test splitting, evaluation, and
serialization classes for the Serenity student mental health models.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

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

    # Data split (70% train / 15% val / 15% test)
    VAL_SIZE = 0.15
    TEST_SIZE = 0.15
    CV_FOLDS = 5

    # Model parameters
    RF_N_ESTIMATORS = 150
    RF_MAX_DEPTH = 15
    RF_MIN_SAMPLES_SPLIT = 10

    # Numeric features (medians fitted on training split only)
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
    MODEL_STATUS_PATH = str(ML_DIR / "model_status.json")
    DATASET_PATH = str(REPO_ROOT / "students_mental_health_survey.csv")
    DATABASE_PATH = str(REPO_ROOT / "students_mental_health.db")

    @classmethod
    def raw_feature_columns(cls) -> List[str]:
        """Ordered list of the 17 raw survey input columns."""
        return (
            list(cls.NUMERIC_FEATURES)
            + list(cls.ORDINAL_MAPPINGS.keys())
            + list(cls.NOMINAL_FEATURES)
            + list(cls.BINARY_MAPPINGS.keys())
        )


def build_preprocessor() -> ColumnTransformer:
    """
    Build an unfitted scikit-learn ColumnTransformer for the 17 survey features.

    All imputers and encoders are fitted strictly on the training split inside
    train() or inside cross-validation folds to prevent data leakage.
    """
    transformers: List[Tuple[str, Any, List[str]]] = [
        ("numeric", SimpleImputer(strategy="median"), list(Config.NUMERIC_FEATURES))
    ]

    for feature, categories in Config.ORDINAL_MAPPINGS.items():
        ord_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=[categories],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformers.append((f"ord_{feature}", ord_pipe, [feature]))

    for feature in Config.BINARY_MAPPINGS:
        bin_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=[["No", "Yes"]],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformers.append((f"bin_{feature}", bin_pipe, [feature]))

    nom_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    transformers.append(("nominal", nom_pipe, list(Config.NOMINAL_FEATURES)))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def split_raw_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Split raw dataframe into train (70%), validation (15%), and test (15%) sets."""
    raw_cols = Config.raw_feature_columns()
    X_raw = df[raw_cols].copy()
    y = df["Mental_Health_Risk"].values

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_raw, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=Config.VAL_SIZE / (1 - Config.TEST_SIZE),
        random_state=Config.RANDOM_STATE,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


class DataProcessor:
    """Handle data loading, target creation, and leak-free feature preprocessing."""

    def __init__(self):
        self.column_transformer: ColumnTransformer | None = None
        self.nominal_columns: List[str] = []
        self.feature_columns: List[str] = []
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

    def _extract_defaults_from_transformer(
        self, ct: ColumnTransformer
    ) -> Dict[str, Any]:
        """Extract training-split medians/modes directly from fitted SimpleImputers."""
        defaults: Dict[str, Any] = {}
        num_imputer: SimpleImputer = ct.named_transformers_["numeric"]
        for col, stat in zip(Config.NUMERIC_FEATURES, num_imputer.statistics_):
            defaults[col] = float(stat)

        for feature in Config.ORDINAL_MAPPINGS:
            pipe: Pipeline = ct.named_transformers_[f"ord_{feature}"]
            defaults[feature] = str(pipe.named_steps["imputer"].statistics_[0])

        for feature in Config.BINARY_MAPPINGS:
            pipe = ct.named_transformers_[f"bin_{feature}"]
            defaults[feature] = str(pipe.named_steps["imputer"].statistics_[0])

        nom_pipe: Pipeline = ct.named_transformers_["nominal"]
        for col, stat in zip(
            Config.NOMINAL_FEATURES, nom_pipe.named_steps["imputer"].statistics_
        ):
            defaults[col] = str(stat)

        return defaults

    def _build_output_feature_names(self, ct: ColumnTransformer) -> List[str]:
        """Construct clean ordered feature column names matching the ColumnTransformer."""
        nom_encoder: OneHotEncoder = ct.named_transformers_["nominal"].named_steps[
            "encoder"
        ]
        self.nominal_columns = list(
            nom_encoder.get_feature_names_out(Config.NOMINAL_FEATURES)
        )
        return (
            list(Config.NUMERIC_FEATURES)
            + [f"{f}_encoded" for f in Config.ORDINAL_MAPPINGS]
            + [f"{f}_encoded" for f in Config.BINARY_MAPPINGS]
            + list(self.nominal_columns)
        )

    def _ensure_raw_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure all expected raw columns exist (missing columns filled with NaN/default)."""
        df_aligned = df.copy()
        for col in Config.raw_feature_columns():
            if col not in df_aligned.columns:
                df_aligned[col] = self.feature_defaults.get(col, np.nan)
        return df_aligned[Config.raw_feature_columns()]

    def preprocess_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Fit (on training data only) or transform raw features via ColumnTransformer.
        """
        df_raw = self._ensure_raw_columns(df)

        if fit:
            self.column_transformer = build_preprocessor()
            arr = self.column_transformer.fit_transform(df_raw)
            self.feature_defaults = self._extract_defaults_from_transformer(
                self.column_transformer
            )
            self.feature_columns = self._build_output_feature_names(
                self.column_transformer
            )
            self.is_fitted = True
        else:
            if not self.is_fitted or self.column_transformer is None:
                raise ValueError("DataProcessor must be fitted before transforming.")
            arr = self.column_transformer.transform(df_raw)

        return pd.DataFrame(arr, columns=self.feature_columns, index=df.index)

    def get_feature_columns(self) -> List[str]:
        """Get ordered list of modeled feature columns."""
        if self.feature_columns:
            return list(self.feature_columns)
        feature_cols = (
            list(Config.NUMERIC_FEATURES)
            + [f"{f}_encoded" for f in Config.ORDINAL_MAPPINGS]
            + [f"{f}_encoded" for f in Config.BINARY_MAPPINGS]
        )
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
        """
        Split raw data first, fit preprocessing on training split only, and train.
        """
        print("\n" + "=" * 70)
        print("TRAINING MENTAL HEALTH RISK PREDICTOR")
        print("=" * 70)

        df = self.processor.create_target_variable(df)
        print("✓ Created composite mental health risk score")

        X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_raw_data(df)

        # Fit imputers and encoders strictly on X_train_raw
        X_train_df = self.processor.preprocess_features(X_train_raw, fit=True)
        X_val_df = self.processor.preprocess_features(X_val_raw, fit=False)
        X_test_df = self.processor.preprocess_features(X_test_raw, fit=False)

        self.feature_columns = self.processor.get_feature_columns()
        print(f"✓ Preprocessed features (fit on train split only): {len(self.feature_columns)} columns")

        X_train = X_train_df[self.feature_columns].values
        X_val = X_val_df[self.feature_columns].values
        X_test = X_test_df[self.feature_columns].values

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
            print(f"\nRunning {Config.CV_FOLDS}-fold leak-free cross-validation...")
            kfold = KFold(
                n_splits=Config.CV_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE
            )
            cv_pipeline = Pipeline(
                [
                    ("prep", build_preprocessor()),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=Config.RF_N_ESTIMATORS,
                            max_depth=Config.RF_MAX_DEPTH,
                            min_samples_split=Config.RF_MIN_SAMPLES_SPLIT,
                            random_state=Config.RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            cv_scores = cross_val_score(
                cv_pipeline,
                X_train_raw,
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
            "available_columns": list(self.feature_columns),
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
        X = df_processed[self.feature_columns].values

        risk_scores = np.clip(self.regressor.predict(X), 0, 1)
        feature_importance = self.get_feature_importance(self.feature_columns)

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
                    self.feature_columns[j]: float(shap_values[i, j])
                    for j in range(len(self.feature_columns))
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
        """Identify primary risk factor using threshold rules (not per-row model attributions)."""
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
