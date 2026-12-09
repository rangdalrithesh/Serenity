"""
Rigorous leak-free model comparison and signal evaluation for Serenity.

Compares Dummy baselines, linear/regularized models, Random Forest variants,
and HistGradientBoostingRegressor using identical train/val/test splits and
5-fold CV on the training split. Writes JSON and Markdown reports to
backend/ml/reports/.

Usage:
    python backend/ml/evaluate_models.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.pipeline import (  # noqa: E402
    Config,
    DataProcessor,
    build_preprocessor,
    split_raw_data,
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
JSON_REPORT_PATH = REPORTS_DIR / "model_evaluation.json"
MD_REPORT_PATH = REPORTS_DIR / "model_evaluation.md"
MODEL_STATUS_PATH = Path(Config.MODEL_STATUS_PATH)

MIN_CV_MAE_IMPROVEMENT_RATIO = 0.05
MIN_TEST_R2 = 0.05


def _bootstrap_mae_diff_ci(
    baseline_abs_err: np.ndarray,
    model_abs_err: np.ndarray,
    n_boot: int = 1000,
    seed: int = Config.RANDOM_STATE,
) -> Tuple[float, float]:
    """Bootstrap 95% CI on (baseline_mae - model_mae); positive means model is better."""
    rng = np.random.default_rng(seed)
    n = len(baseline_abs_err)
    diffs = np.empty(n_boot, dtype=float)
    diff_vec = baseline_abs_err - model_abs_err
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(diff_vec[idx].mean())
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def _build_candidate_models() -> List[Tuple[str, Any, bool]]:
    """Return (name, estimator, scale_for_linear) tuples."""
    return [
        ("Dummy (mean)", DummyRegressor(strategy="mean"), False),
        ("Dummy (median)", DummyRegressor(strategy="median"), False),
        ("LinearRegression", LinearRegression(), True),
        ("RidgeCV", RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 500.0], cv=5), True),
        (
            "LassoCV",
            LassoCV(
                alphas=[0.0001, 0.001, 0.01, 0.1],
                cv=5,
                random_state=Config.RANDOM_STATE,
                max_iter=5000,
            ),
            True,
        ),
        (
            "RandomForest (current)",
            RandomForestRegressor(
                n_estimators=Config.RF_N_ESTIMATORS,
                max_depth=Config.RF_MAX_DEPTH,
                min_samples_split=Config.RF_MIN_SAMPLES_SPLIT,
                random_state=Config.RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "RandomForest (regularized)",
            RandomForestRegressor(
                n_estimators=Config.RF_N_ESTIMATORS,
                max_depth=6,
                min_samples_leaf=20,
                random_state=Config.RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(
                max_depth=4,
                min_samples_leaf=20,
                learning_rate=0.05,
                max_iter=150,
                random_state=Config.RANDOM_STATE,
            ),
            False,
        ),
    ]


def _make_pipeline(estimator: Any, scale: bool) -> Pipeline:
    steps: List[Tuple[str, Any]] = [("prep", build_preprocessor())]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def _compute_correlations(
    X_train_raw: pd.DataFrame, y_train: np.ndarray
) -> Dict[str, Any]:
    """Compute Pearson/Spearman for numeric features and category means on training split."""
    numeric_rows = []
    for col in Config.NUMERIC_FEATURES:
        series = X_train_raw[col]
        valid = series.notna()
        x_vals = series[valid].astype(float).values
        y_vals = y_train[valid.values]
        pr, pp = pearsonr(x_vals, y_vals)
        sr, sp = spearmanr(x_vals, y_vals)
        numeric_rows.append(
            {
                "feature": col,
                "n": int(valid.sum()),
                "pearson_r": round(float(pr), 4),
                "pearson_p": round(float(pp), 4),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": round(float(sp), 4),
            }
        )

    categorical_cols = (
        list(Config.ORDINAL_MAPPINGS.keys())
        + list(Config.NOMINAL_FEATURES)
        + list(Config.BINARY_MAPPINGS.keys())
    )
    categorical_rows = []
    df_tmp = X_train_raw.copy()
    df_tmp["_target"] = y_train
    for col in categorical_cols:
        grouped = (
            df_tmp.assign(**{col: df_tmp[col].fillna("(Missing)")})
            .groupby(col, dropna=False)["_target"]
            .agg(["count", "mean", "std"])
            .reset_index()
        )
        for _, r in grouped.iterrows():
            categorical_rows.append(
                {
                    "feature": col,
                    "category": str(r[col]),
                    "count": int(r["count"]),
                    "target_mean": round(float(r["mean"]), 4),
                    "target_std": round(float(r["std"]) if pd.notna(r["std"]) else 0.0, 4),
                }
            )

    return {
        "sample_scope": f"training_split (n={len(X_train_raw)})",
        "numeric": numeric_rows,
        "categorical": categorical_rows,
    }


def _evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def run_evaluation(save_reports: bool = True) -> Dict[str, Any]:
    """Run full leak-free comparison and write JSON + Markdown reports."""
    dataset_path = Path(Config.DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    processor = DataProcessor()
    df = processor.load_csv(str(dataset_path))
    df = processor.create_target_variable(df)

    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_raw_data(df)
    kfold = KFold(
        n_splits=Config.CV_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE
    )
    folds = list(kfold.split(X_train_raw))

    results: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_abs_errors: Dict[str, np.ndarray] = {}
    cv_fold_maes_map: Dict[str, List[float]] = {}

    for name, est, scale in _build_candidate_models():
        fold_maes: List[float] = []
        fold_rmses: List[float] = []
        fold_r2s: List[float] = []
        for tr_idx, va_idx in folds:
            fold_pipe = _make_pipeline(est, scale)
            X_f_tr = X_train_raw.iloc[tr_idx]
            y_f_tr = y_train[tr_idx]
            X_f_va = X_train_raw.iloc[va_idx]
            y_f_va = y_train[va_idx]
            fold_pipe.fit(X_f_tr, y_f_tr)
            pred_va = fold_pipe.predict(X_f_va)
            fold_maes.append(float(mean_absolute_error(y_f_va, pred_va)))
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_f_va, pred_va))))
            fold_r2s.append(float(r2_score(y_f_va, pred_va)))

        pipe = _make_pipeline(est, scale)
        pipe.fit(X_train_raw, y_train)
        fitted_pipelines[name] = pipe

        train_pred = pipe.predict(X_train_raw)
        val_pred = pipe.predict(X_val_raw)
        test_pred = pipe.predict(X_test_raw)

        test_abs_errors[name] = np.abs(y_test - test_pred)
        cv_fold_maes_map[name] = fold_maes

        row = {
            "model": name,
            "train": _evaluate_metrics(y_train, train_pred),
            "cv": {
                "mae_mean": round(float(np.mean(fold_maes)), 4),
                "mae_std": round(float(np.std(fold_maes)), 4),
                "rmse_mean": round(float(np.mean(fold_rmses)), 4),
                "r2_mean": round(float(np.mean(fold_r2s)), 4),
                "fold_maes": [round(x, 4) for x in fold_maes],
            },
            "val": _evaluate_metrics(y_val, val_pred),
            "test": _evaluate_metrics(y_test, test_pred),
        }
        results.append(row)

    # Compare every model against Dummy (mean)
    baseline_name = "Dummy (mean)"
    baseline_cv_folds = np.array(cv_fold_maes_map[baseline_name])
    baseline_cv_mae = float(np.mean(baseline_cv_folds))
    baseline_test_err = test_abs_errors[baseline_name]
    baseline_test_mae = float(np.mean(baseline_test_err))

    for row in results:
        name = row["model"]
        model_cv_folds = np.array(cv_fold_maes_map[name])
        fold_diffs = baseline_cv_folds - model_cv_folds
        ci_low, ci_high = _bootstrap_mae_diff_ci(baseline_test_err, test_abs_errors[name])
        test_diff = baseline_test_mae - float(np.mean(test_abs_errors[name]))
        cv_imp_pct = (
            (baseline_cv_mae - float(np.mean(model_cv_folds))) / baseline_cv_mae
        ) * 100.0
        row["vs_mean_baseline"] = {
            "cv_mae_improvement_pct": round(float(cv_imp_pct), 2),
            "cv_fold_mae_diff_mean": round(float(np.mean(fold_diffs)), 4),
            "cv_fold_mae_diff_std": round(float(np.std(fold_diffs)), 4),
            "test_mae_diff": round(float(test_diff), 4),
            "test_mae_diff_bootstrap_ci95": [round(ci_low, 4), round(ci_high, 4)],
        }

    # Best non-dummy model by CV MAE (tie-breaker: test MAE)
    non_dummy = [r for r in results if not r["model"].startswith("Dummy")]
    best_model_row = min(non_dummy, key=lambda r: (r["cv"]["mae_mean"], r["test"]["mae"]))
    best_model_name = best_model_row["model"]
    best_pipe = fitted_pipelines[best_model_name]

    perm = permutation_importance(
        best_pipe,
        X_test_raw,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=Config.RANDOM_STATE,
        n_jobs=-1,
    )
    perm_rows = [
        {
            "feature": col,
            "importance_mean": round(float(perm.importances_mean[i]), 5),
            "importance_std": round(float(perm.importances_std[i]), 5),
        }
        for i, col in enumerate(X_test_raw.columns)
    ]
    perm_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    # Specifically inspect RandomForest (current) for the gating verdict
    rf_row = next(r for r in results if r["model"] == "RandomForest (current)")
    best_cv_imp_ratio = best_model_row["vs_mean_baseline"]["cv_mae_improvement_pct"] / 100.0
    rf_cv_imp_ratio = rf_row["vs_mean_baseline"]["cv_mae_improvement_pct"] / 100.0

    any_usable = (
        best_cv_imp_ratio >= MIN_CV_MAE_IMPROVEMENT_RATIO
        and best_model_row["test"]["r2"] > MIN_TEST_R2
    )
    rf_usable = (
        rf_cv_imp_ratio >= MIN_CV_MAE_IMPROVEMENT_RATIO
        and rf_row["test"]["r2"] > MIN_TEST_R2
    )

    verdict = (
        "model beats the baseline by a meaningful margin"
        if any_usable
        else "no model beats the baseline; the data shows no usable signal for these features"
    )

    correlations = _compute_correlations(X_train_raw, y_train)

    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.name),
        "dataset_rows": int(len(df)),
        "split_sizes": {
            "train": int(len(X_train_raw)),
            "validation": int(len(X_val_raw)),
            "test": int(len(X_test_raw)),
        },
        "target_summary": {
            "mean": round(float(y_train.mean()), 4),
            "std": round(float(y_train.std()), 4),
            "test_mean": round(float(y_test.mean()), 4),
            "test_std": round(float(y_test.std()), 4),
        },
        "models": results,
        "best_non_dummy_model": best_model_name,
        "permutation_importance_test": {
            "model": best_model_name,
            "metric": "neg_mean_absolute_error (higher = larger MAE increase when shuffled)",
            "n_repeats": 10,
            "features": perm_rows,
        },
        "correlations": correlations,
        "gating_rule": {
            "min_cv_mae_improvement_ratio": MIN_CV_MAE_IMPROVEMENT_RATIO,
            "min_test_r2": MIN_TEST_R2,
            "any_model_usable": any_usable,
            "random_forest_usable": rf_usable,
        },
        "verdict": verdict,
    }

    if save_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        JSON_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        MD_REPORT_PATH.write_text(_format_markdown_report(report), encoding="utf-8")

    return report


def _format_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Serenity Model Evaluation Report",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Dataset:** `{report['dataset']}` ({report['dataset_rows']} rows)",
        (
            f"- **Splits:** Train {report['split_sizes']['train']} | "
            f"Validation {report['split_sizes']['validation']} | "
            f"Test {report['split_sizes']['test']}"
        ),
        (
            f"- **Target (`Mental_Health_Risk`) train mean / std:** "
            f"`{report['target_summary']['mean']:.4f}` / `{report['target_summary']['std']:.4f}`"
        ),
        f"- **Verdict:** **{report['verdict']}**",
        "",
        "## 1. Model Comparison (Train, 5-Fold CV on Train, Test)",
        "",
        "| Model | Train MAE | Train R² | CV MAE (± std) | Test MAE | Test RMSE | Test R² | CV MAE Δ vs Mean | Test MAE Diff [95% Boot CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        vs = m["vs_mean_baseline"]
        ci = vs["test_mae_diff_bootstrap_ci95"]
        lines.append(
            f"| {m['model']} | {m['train']['mae']:.4f} | {m['train']['r2']:.4f} | "
            f"{m['cv']['mae_mean']:.4f} (±{m['cv']['mae_std']:.4f}) | "
            f"{m['test']['mae']:.4f} | {m['test']['rmse']:.4f} | {m['test']['r2']:.4f} | "
            f"{vs['cv_mae_improvement_pct']:+.2f}% | "
            f"{vs['test_mae_diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |"
        )

    lines.extend(
        [
            "",
            f"## 2. Test-Set Permutation Importance (`{report['permutation_importance_test']['model']}`)",
            "",
            "| Feature | MAE Impact (Mean) | Std |",
            "|---|---:|---:|",
        ]
    )
    for row in report["permutation_importance_test"]["features"]:
        lines.append(
            f"| {row['feature']} | {row['importance_mean']:+.5f} | {row['importance_std']:.5f} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Feature Correlations ({report['correlations']['sample_scope']})",
            "",
            "### Numeric Features",
            "",
            "| Feature | n | Pearson r | Pearson p | Spearman rho | Spearman p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["correlations"]["numeric"]:
        lines.append(
            f"| {row['feature']} | {row['n']} | {row['pearson_r']:+.4f} | {row['pearson_p']:.4f} | "
            f"{row['spearman_rho']:+.4f} | {row['spearman_p']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Categorical Feature Means",
            "",
            "| Feature | Category | Count | Target Mean | Target Std |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in report["correlations"]["categorical"]:
        lines.append(
            f"| {row['feature']} | {row['category']} | {row['count']} | "
            f"{row['target_mean']:.4f} | {row['target_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Gating Rule",
            f"- Requires CV MAE improvement >= `{report['gating_rule']['min_cv_mae_improvement_ratio']:.0%}` over `Dummy (mean)` AND test R² > `{report['gating_rule']['min_test_r2']}`.",
            f"- `any_model_usable`: `{report['gating_rule']['any_model_usable']}`",
            f"- `random_forest_usable`: `{report['gating_rule']['random_forest_usable']}`",
            "",
        ]
    )
    return "\n".join(lines)


def write_model_status(
    report: Dict[str, Any], status_path: Path | None = None
) -> Dict[str, Any]:
    """
    Persist model_status.json deciding whether the trained model is usable.

    Gating rule: RandomForest (current) CV MAE must beat Dummy (mean) CV MAE by
    at least 5% AND test R² must be strictly above 0.05.
    """
    target_path = Path(status_path) if status_path is not None else MODEL_STATUS_PATH
    rf_row = next(r for r in report["models"] if r["model"] == "RandomForest (current)")
    mean_row = next(r for r in report["models"] if r["model"] == "Dummy (mean)")
    best_name = report["best_non_dummy_model"]
    best_row = next(r for r in report["models"] if r["model"] == best_name)

    rf_imp_pct = float(rf_row["vs_mean_baseline"]["cv_mae_improvement_pct"])
    rf_test_r2 = float(rf_row["test"]["r2"])
    usable = bool(
        (rf_imp_pct / 100.0) >= MIN_CV_MAE_IMPROVEMENT_RATIO
        and rf_test_r2 > MIN_TEST_R2
    )

    if usable:
        reason = (
            f"RandomForest CV MAE improved by {rf_imp_pct:+.2f}% (>= 5.0%) "
            f"and test R² is {rf_test_r2:.4f} (> 0.05)."
        )
    else:
        reason = (
            f"RandomForest CV MAE improvement ({rf_imp_pct:+.2f}%) is below 5.0% "
            f"and test R² ({rf_test_r2:.4f}) is below 0.05; verdict: {report['verdict']}."
        )

    status = {
        "usable": usable,
        "reason": reason,
        "rule": {
            "min_cv_mae_improvement_ratio": MIN_CV_MAE_IMPROVEMENT_RATIO,
            "min_test_r2": MIN_TEST_R2,
        },
        "metrics": {
            "model": rf_row["model"],
            "cv_mae_mean": rf_row["cv"]["mae_mean"],
            "baseline_cv_mae_mean": mean_row["cv"]["mae_mean"],
            "cv_mae_improvement_pct": rf_imp_pct,
            "test_mae": rf_row["test"]["mae"],
            "baseline_test_mae": mean_row["test"]["mae"],
            "test_r2": rf_test_r2,
            "best_candidate_model": best_name,
            "best_candidate_cv_mae_improvement_pct": best_row["vs_mean_baseline"][
                "cv_mae_improvement_pct"
            ],
            "best_candidate_test_r2": best_row["test"]["r2"],
        },
        "evaluated_at": report["generated_at"],
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def main() -> None:
    report = run_evaluation(save_reports=True)
    status = write_model_status(report)
    print("\n" + "=" * 78)
    print("SERENITY MODEL COMPARISON SUMMARY")
    print("=" * 78)
    for m in report["models"]:
        vs = m["vs_mean_baseline"]
        ci = vs["test_mae_diff_bootstrap_ci95"]
        print(
            f"{m['model']:28} | "
            f"Train R2={m['train']['r2']:+.4f} | "
            f"CV MAE={m['cv']['mae_mean']:.4f} | "
            f"Test MAE={m['test']['mae']:.4f} | "
            f"Test R2={m['test']['r2']:+.4f} | "
            f"BootCI={ci}"
        )
    print("-" * 78)
    print(f"Best non-dummy model (CV MAE): {report['best_non_dummy_model']}")
    print(f"Saved JSON report: {JSON_REPORT_PATH}")
    print(f"Saved MD report:   {MD_REPORT_PATH}")
    print(f"Saved status:      {MODEL_STATUS_PATH} (usable={status['usable']})")
    print(f"VERDICT: {report['verdict']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
