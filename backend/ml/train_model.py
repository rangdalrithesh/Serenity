"""
Train the Serenity RandomForestRegressor model and save the artifact to backend/ml/.

Usage (from repo root or backend/):
    python backend/ml/train_model.py
"""

from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.pipeline import Config, MentalHealthPredictor, print_evaluation_report  # noqa: E402


def main() -> None:
    repo_root = BACKEND_DIR.parent
    dataset_path = repo_root / "students_mental_health_survey.csv"
    output_path = Path(__file__).resolve().parent / "student_mh_model.pkl"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Survey dataset not found at {dataset_path}")

    predictor = MentalHealthPredictor()
    df = predictor.processor.load_csv(str(dataset_path))
    metrics = predictor.train(df, use_cross_validation=True)
    print_evaluation_report(metrics)
    saved_path = predictor.save(str(output_path), compress=3)

    size_mb = saved_path.stat().st_size / (1024 * 1024)
    print(f"Artifact size: {size_mb:.2f} MB")
    print(f"Stored feature defaults ({len(predictor.processor.feature_defaults)}):")
    for key, val in predictor.processor.feature_defaults.items():
        print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
