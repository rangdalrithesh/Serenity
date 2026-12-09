# Serenity Engineering Log (Mistakes, Root Causes & Fixes)

Factual record of engineering and ML issues identified in the Serenity repository, how each was discovered, its root cause, the fix applied, and how the fix was verified.

---

### M-01: `/api/predict` and `/api/feature-importance` were disconnected from the ML pipeline
- **Where:** `backend/app.py` (`_compute_stress_score`, `predict`, `feature_importance`)
- **What was wrong:** Before commit `e44c4d1`, `/api/predict` and `/api/checkin` called `_compute_stress_score()`, a hardcoded 7-weight linear formula, and `/api/feature-importance` returned 7 hardcoded weights (`0.28, 0.22, 0.15, 0.12, 0.10, 0.08, 0.05`). `students_mh_ml_pipeline.py` was never imported or loaded by the Flask app.
- **Why it matters / impact:** The app claimed to run an ML-backed stress model while serving fixed heuristic numbers and static chart weights.
- **How it was found:** Direct inspection of `backend/app.py` against `students_mh_ml_pipeline.py`.
- **Root cause:** The ML script was built standalone during exploration and never packaged as a backend service.
- **Fix:** Added `backend/ml/pipeline.py`, `backend/ml/train_model.py`, and `backend/services/ml_service.py`, and wired `/api/predict`, `/api/checkin`, and `/api/feature-importance` to `ml_service` in commit `e44c4d1`.
- **How we verified the fix:** `unittest` suite (`backend/tests/test_ml_service.py`) verified `"source": "random_forest"` and 17 grouped importances; later updated by M-03/M-12 so gating routes to `"heuristic"` when no usable signal exists.
- **Lesson:** Connect offline notebooks/scripts to the serving boundary early with an integration test.

---

### M-02: Hardcoded `/mnt/user-data/uploads/` dataset path in training script
- **Where:** `students_mh_ml_pipeline.py` (`main`)
- **What was wrong:** `main()` called `pd.read_csv('/mnt/user-data/uploads/students_mental_health_survey.csv')`, a Linux sandbox-specific upload path that did not exist in the repository or on Windows/Render.
- **Why it matters / impact:** Running the pipeline on any developer machine or CI/Render environment raised `FileNotFoundError`.
- **How it was found:** Reading `students_mh_ml_pipeline.py` before executing training.
- **Root cause:** Prototyping path left in `main()` after moving the script into the repository.
- **Fix:** Replaced with `Config.DATASET_PATH` resolved relative to `Path(__file__).resolve().parent` in `backend/ml/train_model.py` and `students_mh_ml_pipeline.py` (commit `e44c4d1`).
- **How we verified the fix:** Executed `python backend/ml/train_model.py` on Windows and auto-training on Render Linux (`00f3168`).
- **Lesson:** Always resolve data/artifact paths relative to `Path(__file__).resolve()` or environment variables.

---

### M-03: Model evaluated without a baseline; test R² ~ 0 (no predictive signal)
- **Where:** `students_mh_ml_pipeline.py` / `backend/ml/train_model.py`
- **What was wrong:** The pipeline printed MAE (`0.1490`), RMSE (`0.1825`), and R² (`-0.0002`) without comparing against a constant baseline. On `students_mental_health_survey.csv` (target mean `0.4641`, std `0.1839`), `DummyRegressor(strategy="mean")` gets test MAE `0.1483`, RMSE `0.1825`, R² `-0.0001`. Numeric correlations with the target are near zero (`Semester_Credit_Load: 0.020`, `Financial_Stress: -0.012`, `CGPA: -0.012`).
- **Why it matters / impact:** Serving a Random Forest that performs no better than predicting the dataset mean misleads users and clinicians into trusting meaningless predictions.
- **How it was found:** Comparing `train_model.py` test metrics against `DummyRegressor(strategy="mean")` and feature-target correlations.
- **Root cause:** Evaluating an ML model on absolute MAE alone (`0.149`) without a dummy baseline hid that the features carry negligible signal for the composite target.
- **Fix:** Added `backend/ml/evaluate_models.py` (commit `016223a`) comparing 8 models with 5-fold CV, bootstrap 95% CIs, and correlations; added `backend/ml/model_status.json` gating (`usable: false`) so `ml_service.py` routes to the transparent heuristic and returns `"kind": "scoring_weights"` (commit `c80af73`).
- **How we verified the fix:** `evaluate_models.py` showed `Dummy (mean)` test MAE `0.1483` vs `RandomForest (current)` test MAE `0.1490` (`Test R² = -0.0006`, BootCI `[-0.0036, +0.0023]`) and `LassoCV` best test R² `0.0292`; `ml_service.predict_stress()` verified returning `"source": "heuristic"` and `get_feature_importance()` returning `"kind": "scoring_weights"`.
- **Lesson:** Always benchmark every ML model against `DummyRegressor` before interpreting MAE or deploying it.

---

### M-04: Severe overfitting in `RandomForestRegressor` (Train R² `0.5759` vs Test R² `-0.0002`)
- **Where:** `backend/ml/pipeline.py` (`Config.RF_MAX_DEPTH = 15`, `RF_MIN_SAMPLES_SPLIT = 10`)
- **What was wrong:** With `max_depth=15` on 4,914 training rows and weak/noisy features, the Random Forest memorized training splits (`train_mae=0.0958`, `train_r2=0.5759`) while failing to generalize (`val_r2=-0.0127`, `test_r2=-0.0002`).
- **Why it matters / impact:** High training scores give false confidence during development while unseen predictions collapse to noise around the mean.
- **How it was found:** Side-by-side inspection of training vs. validation/test R² from `train_model.py`.
- **Root cause:** Deep tree hyperparameters (`max_depth=15`) fitting noise in a low-signal survey dataset.
- **Fix:** Added regularized `RandomForestRegressor` (`max_depth=6, min_samples_leaf=20`), `RidgeCV`, `LassoCV`, and `HistGradientBoostingRegressor` in `backend/ml/evaluate_models.py` (`016223a`), and gated the overfit model off via `model_status.json` (`c80af73`).
- **How we verified the fix:** Regularizing RF reduced the train/test gap (`Train R² = 0.1013` vs `Test R² = 0.0233`), confirming the dataset has almost no predictive signal; gating keeps `usable=false`.
- **Lesson:** Check train-vs-validation gaps immediately and test simpler/regularized baselines first.

---

### M-05: Imputation and feature-default calculation fitted before train/val/test split (data leakage)
- **Where:** `backend/ml/pipeline.py` (`DataProcessor._handle_missing_values`, `MentalHealthPredictor.train`)
- **What was wrong:** `MentalHealthPredictor.train()` called `self.processor.preprocess_features(df, fit=True)` on all 7,022 rows *before* calling `train_test_split()`. As a result, `CGPA` median (`12` nulls), `Substance_Use` mode (`15` nulls), `Relationship_Status` mode, and `feature_defaults` were computed using validation and test rows.
- **Why it matters / impact:** Validation and test evaluation leak distribution statistics from held-out splits, violating strict out-of-sample evaluation.
- **How it was found:** Code audit of `MentalHealthPredictor.train()` in `backend/ml/pipeline.py`.
- **Root cause:** Preprocessing the entire DataFrame once up front before splitting `X` and `y`.
- **Fix:** Split raw data first via `split_raw_data()` before fitting `ColumnTransformer` imputers and encoders strictly on `X_train` in `backend/ml/pipeline.py` (commit `dcb47ca`).
- **How we verified the fix:** Re-running `train_model.py` showed training-split defaults (`CGPA: 3.49`, `Residence_Type: Off-Campus`) differed from full-dataset statistics (`3.50`, `On-Campus`); verified with unit test asserting fitted imputer statistics match `X_train`.
- **Lesson:** Always split raw rows first and fit preprocessing inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` on training folds only.

---

### M-06: Hardcoded placeholder confidence `0.85` in database prediction logger
- **Where:** `students_mh_ml_pipeline.py` (`store_predictions`, line 173)
- **What was wrong:** `store_predictions()` inserts `0.85  # Placeholder confidence` into `ml_predictions.confidence_score` for every prediction regardless of model accuracy or input uncertainty.
- **Why it matters / impact:** Downstream database queries or dashboards reading `confidence_score` would display a fabricated 85% confidence even for a zero-R² model.
- **How it was found:** Line-by-line review of `students_mh_ml_pipeline.py`.
- **Root cause:** Prototype placeholder left in `store_predictions` (note: `backend/app.py` does not call `store_predictions`; it writes to `serenity_checkins`).
- **Fix:** Documented as legacy CLI-only function (`students_mh_ml_pipeline.py:173`). `backend/app.py` writes check-ins to `serenity_checkins` and does not call `store_predictions()` or expose `0.85` anywhere in the web app.
- **How we verified the fix:** Verified `0.85  # Placeholder confidence` at `students_mh_ml_pipeline.py:173` and confirmed `app.py` has no references to `store_predictions` or `ml_predictions`.
- **Lesson:** Never hardcode placeholder confidence/accuracy numbers into persisted database columns.

---

### M-07: `CGPA CHECK (0.0 to 4.0)` constraint assumes a 4-point scale
- **Where:** `students_mh_database_schema.sql` (`students.cgpa`, line 17) and `serenity-frontend/src/pages/CheckInPage.tsx`
- **What was wrong:** `students` enforces `CHECK(cgpa >= 0.0 AND cgpa <= 4.0)`. While this matches `students_mental_health_survey.csv` (`2.44–4.00`), students on a 10-point GPA scale (common in India, where Tele-MANAS / `112` apply) cannot enter their native GPA without converting to 4.0, and raw SQL inserts with `cgpa > 4.0` fail.
- **Why it matters / impact:** Silent clamping (`ml_service.py` clamps `cgpa` to `4.0`) or `IntegrityError` in normalized DB inserts if a 10-point GPA is entered.
- **How it was found:** Schema audit of `students_mh_database_schema.sql` alongside check-in UI inputs.
- **Root cause:** Schema constraint copied the survey dataset's 4.0 scale without noting scale assumptions or supporting conversion.
- **Fix:** Documented clearly in `CheckInPage.tsx` (`0.0 – 4.0` label) and in `README.md` limitations; schema left untouched to match the survey dataset.
- **How we verified the fix:** Verified `CHECK(cgpa >= 0.0 AND cgpa <= 4.0)` at `students_mh_database_schema.sql:17` and survey range `2.44–4.00`.
- **Lesson:** Make GPA scale explicit in both UI labels and database constraints.

---

### M-08: SQL views `student_complete_profile` and `high_risk_students` multiply rows on multi-record students
- **Where:** `students_mh_database_schema.sql` (lines 216–264)
- **What was wrong:** `student_complete_profile` `LEFT JOIN`s 6 child tables (`mental_health_assessments`, `lifestyle_factors`, `social_factors`, `support_services`, `medical_history`, `stress_factors`) directly on `student_id`. `high_risk_students` joins `ml_predictions` and `mental_health_assessments` on `student_id`. Because a student can have multiple dated assessments/lifestyle/social/stress rows and unrestricted `support_services` / `ml_predictions` rows, joining across tables creates a Cartesian product per student.
- **Why it matters / impact:** Any aggregate query (`AVG`, `COUNT`) over `student_complete_profile` or `high_risk_students` (such as Query 3 in the schema file) silently double-counts students with longitudinal records.
- **How it was found:** Schema review + verified on a temporary copy of `students_mental_health.db`: inserting 1 extra assessment, 1 extra `support_services` row, and 2 `ml_predictions` rows for `student_id=1` expanded `student_complete_profile` from 1 row to **4 rows** and `high_risk_students` to **4 rows**.
- **Root cause:** Joining multiple 1-to-many child tables without filtering each to its latest record (`MAX(date)` / window function) or joining on `(student_id, date)`.
- **Fix:** Documented in log (the live Flask app uses `serenity_checkins` rather than these views; fixing the views would require latest-per-student subqueries/CTEs if those views are ever queried in production).
- **How we verified the fix:** Reproduced `4` rows for `student_id=1` in both views via SQLite query on a temp copy of `students_mental_health.db`.
- **Lesson:** Never join multiple 1-to-many tables on parent ID alone in analytical SQL views without deduplicating to latest-per-entity or matching dates.

---

### M-09: Rule-based `top_risk_factor` / `top_contributing_factor` presented alongside ML outputs
- **Where:** `backend/ml/pipeline.py` (`_identify_top_factor`) and `backend/services/ml_service.py` (`_select_top_contributing_factor`)
- **What was wrong:** Both functions select the "top factor" using hand-written threshold rules (e.g., `Sleep_Quality == 'Poor'`, `Financial_Stress >= 4`, `Semester_Credit_Load >= 25`) rather than per-prediction model attributions (e.g., SHAP values). Meanwhile the UI displayed this alongside model scores.
- **Why it matters / impact:** Users and therapists could interpret the factor as an explanation produced by the Random Forest when it was actually rule-based (and when gated to heuristic, it should be labeled as a transparent rule/scoring weight).
- **How it was found:** Reviewing `_identify_top_factor` and `_select_top_contributing_factor`.
- **Root cause:** Heuristic factor-picking code written to produce human-readable strings when SHAP wasn't computed at inference time.
- **Fix:** `model_status.json` (`usable: false`, commit `c80af73`) gates off the zero-signal Random Forest so `/api/predict` returns `"source": "heuristic"` and `/api/feature-importance` returns `"kind": "scoring_weights"`; `TherapistDashboardPage.tsx`, `DashboardPage.tsx`, and `StoryPage.tsx` now label scoring weights vs. model importance explicitly (`4113a04`).
- **How we verified the fix:** `pytest backend/tests -v` (`726d1eb`: 8/8 passed) verified `"source": "heuristic"` and `"kind": "scoring_weights"` when `usable=false`, and `"source": "random_forest"` / `"kind": "model_importance"` when `usable=true`; `vite build` succeeded cleanly.
- **Lesson:** Distinguish clearly between per-instance model attributions, global feature importances, and rule-based highlights.

---

### M-10: `pd.get_dummies(..., drop_first=True)` zeroed out nominal features on single-row inference
- **Where:** Original `students_mh_ml_pipeline.py` (`DataProcessor.preprocess_features`, `fit=False`)
- **What was wrong:** Calling `pd.get_dummies(df, columns=Config.NOMINAL_FEATURES, drop_first=True)` on a 1-row DataFrame dropped the *only* category present in that single row, leaving all `Course_*`, `Gender_*`, `Relationship_Status_*`, and `Residence_Type_*` columns as `0`.
- **Why it matters / impact:** Single-student API predictions silently erased the user's `Relationship_Status` (treating `'Single'` identically to the reference category `'In a Relationship'`).
- **How it was found:** Reading `DataProcessor.preprocess_features` before wiring `ml_service.py`.
- **Root cause:** Using `pd.get_dummies(drop_first=True)` at inference time instead of a fitted `OneHotEncoder`.
- **Fix:** Fixed initially in `e44c4d1` via explicit column matching, and replaced cleanly in Task 1 with `sklearn.preprocessing.OneHotEncoder(drop="first", handle_unknown="ignore")` inside `ColumnTransformer`.
- **How we verified the fix:** Unit test `test_every_parameter_mapping_and_clamping` confirmed `Relationship_Status_Single == 1` on single-row input.
- **Lesson:** Never use `pd.get_dummies(drop_first=True)` for single-row inference; use a fitted `OneHotEncoder`.

---

### M-11: Render dashboard build command skipped `train_model.py`, causing silent heuristic fallback in production
- **Where:** `render.yaml` vs. live Render service `https://serenity-rres.onrender.com`
- **What was wrong:** After pushing `e44c4d1`, local tests returned `"source": "random_forest"`, but live Render returned `"source": "heuristic"` because the Render service's dashboard `Build Command` only ran `pip install -r backend/requirements.txt` and never generated `student_mh_model.pkl` (which was gitignored).
- **Why it matters / impact:** Production behaved differently from local verification without raising an error.
- **How it was found:** Probing live `https://serenity-rres.onrender.com/api/predict` and `/api/feature-importance` after push.
- **Root cause:** Relying on `render.yaml` `buildCommand` for an existing manually configured Render service, without verifying live endpoints.
- **Fix:** Added `ensure_model_exists()` on Flask startup in `00f3168`, verified live Render switched to `"random_forest"` (and will switch to honest `"heuristic"` under Task 3's gating rule + `model_status.json` generation).
- **How we verified the fix:** Verified live `https://serenity-rres.onrender.com/api/predict` and `/api/feature-importance` in `task-190`.
- **Lesson:** Always verify the deployed environment directly after pushing, not just local unit tests.

---

### M-12: `OrdinalEncoder(unknown_value=0)` collided with binary category `"No"` (`0`)
- **Where:** `backend/ml/pipeline.py` (`build_preprocessor`)
- **What was wrong:** During the Task 1 refactor to `ColumnTransformer`, binary `OrdinalEncoder(categories=[["No", "Yes"]], unknown_value=0)` failed `fit` with `ValueError: The used value for unknown_value 0 is one of the values already used for encoding the seen categories.`
- **Why it matters / impact:** Training and auto-training crashed on startup until fixed.
- **How it was found:** Immediately running `python backend/ml/train_model.py` and `unittest` after editing `pipeline.py`.
- **Root cause:** `OrdinalEncoder` requires `unknown_value` to be outside `[0, n_categories - 1]`.
- **Fix:** Changed `unknown_value=0` to `unknown_value=-1` in `backend/ml/pipeline.py` (commit `dcb47ca`).
- **How we verified the fix:** `train_model.py` completed cleanly and 7/7 tests in `test_ml_service.py` passed (`726d1eb` expanded suite to 8/8 passing including `test_imputers_fitted_on_training_split_only`).
- **Lesson:** Always run the training script and tests immediately after touching encoder configurations.

---

### M-13: Frontend presented check-in scores as ML/model outputs without source attribution or crisis resources
- **Where:** `serenity-frontend/src/pages/DashboardPage.tsx`, `StoryPage.tsx`, `TherapistDashboardPage.tsx`, `CheckInPage.tsx`
- **What was wrong:** Before commit `4113a04`, UI subtitles read `"Behavioral vs narrative contributions based on the model"`, `"which patterns the model weighs most heavily"`, and `"Model version: students_mh_ml_pipeline v1.0"` even when scores came from the weighted heuristic, optional check-in fields weren't marked as history-only, and pages lacked crisis helpline contacts.
- **Why it matters / impact:** Users and therapists could overestimate the tool's clinical validity or miss crisis support links when distressed.
- **How it was found:** UI honesty audit against the actual `model_status.json` (`usable: false`) gating verdict.
- **Root cause:** Frontend copy assumed an always-active ML model and didn't read `source` or `kind` from the backend API.
- **Fix:** Added `src/config/supportResources.ts` (Tele-MANAS `14416` / `1-800-891-4416`, `112`, `TODO_COLLEGE_COUNSELING_CONTACT`), `<SupportDisclaimer />`, score source badges (`scoreSourceLabel`), dynamic `"Scoring weights"` vs `"Model feature importance"` chart titles, and `"optional — saved to history only"` labels on `CheckInPage.tsx` (commits `9b149e2`, `4113a04`).
- **How we verified the fix:** `npm run build` succeeded in `6.87s` and `TestFlaskAPI` verified `/api/predict` (`source`) and `/api/feature-importance` (`kind`).
- **Lesson:** Always surface the actual scoring mechanism and clear non-clinical boundaries in the UI.
