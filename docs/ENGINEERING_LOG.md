# Serenity Engineering Log (Mistakes, Root Causes & Fixes)

Factual record of engineering and ML issues identified in the Serenity repository, how each was discovered, its root cause, the fix applied, and how the fix was verified. Anything not verified after the latest change is marked `unverified`.

---

### M-01: `/api/predict` and `/api/feature-importance` were disconnected from the ML pipeline
- **Where:** `backend/app.py` (`_compute_stress_score`, `predict`, `feature_importance`)
- **What was wrong:** Before commit `e44c4d1`, `/api/predict` and `/api/checkin` called `_compute_stress_score()`, a hardcoded 7-weight linear formula, and `/api/feature-importance` returned 7 hardcoded weights (`0.28, 0.22, 0.15, 0.12, 0.10, 0.08, 0.05`). `students_mh_ml_pipeline.py` was never imported or loaded by the Flask app.
- **Why it matters / impact:** The app presented itself as ML-backed while serving fixed heuristic numbers and static chart weights.
- **How it was found:** Direct inspection of `backend/app.py` (commit `ba434e0`) against `students_mh_ml_pipeline.py`.
- **Root cause:** The ML script was built standalone during exploration and never packaged as a backend service.
- **Fix:** Added `backend/ml/pipeline.py`, `backend/ml/train_model.py`, and `backend/services/ml_service.py`, and wired `/api/predict`, `/api/checkin`, and `/api/feature-importance` to `ml_service` in commit `e44c4d1` (later gated by `model_status.json` in `c80af73`).
- **How we verified the fix:** `pytest` suite (`backend/tests/test_ml_service.py`) verified both the gated `"heuristic"` path and the `"random_forest"` path when `usable=true`.
- **Lesson:** Connect offline scripts to the serving boundary early with an integration test.

---

### M-02: Hardcoded `/mnt/user-data/uploads/` dataset path in training script
- **Where:** `students_mh_ml_pipeline.py` (`main`)
- **What was wrong:** `main()` called `pd.read_csv('/mnt/user-data/uploads/students_mental_health_survey.csv')`, an environment-specific upload path that did not exist in the repository.
- **Why it matters / impact:** Running the pipeline on another machine or deployment container raised `FileNotFoundError`.
- **How it was found:** Reading `students_mh_ml_pipeline.py` before executing training.
- **Root cause:** Prototyping path left in `main()` after moving the script into the repository.
- **Fix:** Replaced with `Config.DATASET_PATH` resolved relative to `Path(__file__).resolve()` in `backend/ml/pipeline.py`, `backend/ml/train_model.py`, and `students_mh_ml_pipeline.py` (commit `e44c4d1`).
- **How we verified the fix:** Executed `python backend/ml/train_model.py` and `python backend/ml/evaluate_models.py` locally on Windows.
- **Lesson:** Always resolve data and artifact paths relative to `Path(__file__).resolve()` or environment variables.

---

### M-03: Model evaluated without a baseline; no meaningful out-of-sample predictive signal
- **Where:** `students_mh_ml_pipeline.py` / `backend/ml/train_model.py`
- **What was wrong:** The original pipeline reported MAE (`0.1490`) and R² (`-0.0002`) without comparing against a constant baseline. On `students_mental_health_survey.csv` (training target mean `0.4653`, std `0.1838`), `DummyRegressor(strategy="mean")` gets test MAE `0.1483`, RMSE `0.1825`, R² `-0.0001`. Training-split numeric correlations with the target are near zero (`Age r=+0.0065`, `CGPA r=-0.0051`, `Semester_Credit_Load r=+0.0229`, `Financial_Stress r=-0.0112`).
- **Why it matters / impact:** Serving a model that does not meaningfully outperform predicting the mean misleads users into trusting weak or noisy predictions.
- **How it was found:** Comparing `train_model.py` test metrics against `DummyRegressor(strategy="mean")` and feature-target correlations.
- **Root cause:** Evaluating absolute MAE without a dummy baseline hid that the features carry negligible signal for the composite target.
- **Fix:** Added `backend/ml/evaluate_models.py` (commit `016223a`) comparing 8 models with 5-fold CV, 1,000-sample bootstrap 95% CIs, and correlations; added `backend/ml/model_status.json` gating (`usable: false`) in commit `c80af73` so `ml_service.py` routes to the transparent heuristic and returns `"kind": "scoring_weights"`.
- **How we verified the fix:** `evaluate_models.py` showed `Dummy (mean)` test MAE `0.1483` vs. `RandomForest (current)` test MAE `0.1490` (`Test R² = -0.0006`, 95% BootCI `[-0.0036, +0.0023]`) and best candidate `LassoCV` test MAE `0.1477` (`Test R² = +0.0292`, 95% BootCI `[-0.0013, +0.0029]`). `pytest` (`726d1eb`) verified `"source": "heuristic"` and `"kind": "scoring_weights"`.
- **Lesson:** Always benchmark every ML model against `DummyRegressor` before interpreting MAE or deploying it.

---

### M-04: Severe overfitting in `RandomForestRegressor` (Train R² `0.5757` vs Test R² `-0.0006`)
- **Where:** `backend/ml/pipeline.py` (`Config.RF_MAX_DEPTH = 15`, `RF_MIN_SAMPLES_SPLIT = 10`)
- **What was wrong:** With `max_depth=15` on 4,914 training rows and low-signal features, the Random Forest memorized training noise (`train_mae=0.0959`, `train_r2=0.5757`) while failing to generalize (`val_r2=-0.0124`, `test_r2=-0.0006`).
- **Why it matters / impact:** High training R² creates false confidence during development while unseen predictions fail to beat the training mean.
- **How it was found:** Side-by-side inspection of training vs. validation/test R² from `train_model.py` and `evaluate_models.py`.
- **Root cause:** Deep tree hyperparameters (`max_depth=15`) fitting noise in a low-signal survey dataset.
- **Fix:** Added regularized `RandomForestRegressor` (`max_depth=6`, `min_samples_leaf=20`), `RidgeCV`, `LassoCV`, and `HistGradientBoostingRegressor` in `backend/ml/evaluate_models.py` (`016223a`), and gated the overfit model off via `model_status.json` (`c80af73`).
- **How we verified the fix:** Regularizing RF shrank the train/test gap (`Train R² = 0.1013` vs. `Test R² = +0.0233`, CV MAE `0.1453`), confirming the underlying data has insufficient signal to pass the gating threshold (`usable: false`).
- **Lesson:** Check train-vs-validation gaps immediately and test simpler/regularized baselines first.

---

### M-05: Imputation and feature-default calculation fitted before train/val/test split (data leakage)
- **Where:** `backend/ml/pipeline.py` (`DataProcessor._handle_missing_values`, `MentalHealthPredictor.train`)
- **What was wrong:** Before commit `dcb47ca`, `MentalHealthPredictor.train()` called `self.processor.preprocess_features(df, fit=True)` on all 7,022 rows *before* calling `train_test_split()`. As a result, `CGPA` median (`12` nulls), `Substance_Use` mode (`15` nulls), `Relationship_Status` mode, and `feature_defaults` used validation and test rows.
- **Why it matters / impact:** Validation and test evaluation leak distribution statistics from held-out splits, violating strict out-of-sample evaluation.
- **How it was found:** Code audit of `MentalHealthPredictor.train()` in `backend/ml/pipeline.py`.
- **Root cause:** Preprocessing the entire DataFrame once up front before splitting `X` and `y`.
- **Fix:** Split raw data first via `split_raw_data()` before fitting `ColumnTransformer` imputers and encoders strictly on `X_train` (and inside each CV fold) in `backend/ml/pipeline.py` (commit `dcb47ca`).
- **How we verified the fix:** Training-split defaults shifted (`CGPA` median `3.49` vs. full-dataset `3.50`, `Residence_Type` mode `Off-Campus` vs. `On-Campus`), and `test_imputers_fitted_on_training_split_only` (`726d1eb`) verified fitted imputer medians match `X_train` rather than the full dataset.
- **Lesson:** Always split raw rows first and fit preprocessing inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` on training folds only.

---

### M-06: Hardcoded placeholder confidence `0.85` in legacy database prediction logger
- **Where:** `students_mh_ml_pipeline.py` (`store_predictions`, line 173)
- **What was wrong:** `store_predictions()` inserts `0.85  # Placeholder confidence` into `ml_predictions.confidence_score` for every prediction regardless of model accuracy or input uncertainty.
- **Why it matters / impact:** Any consumer reading `ml_predictions.confidence_score` would display a fabricated 85% confidence even for a model gated off for lack of signal.
- **How it was found:** Line-by-line review of `students_mh_ml_pipeline.py`.
- **Root cause:** Prototype placeholder left in `store_predictions` (confirmed that `backend/app.py` writes check-ins to `serenity_checkins` and never calls `store_predictions` or writes to `ml_predictions`).
- **Fix:** Left logged as an existing issue in the legacy CLI script (`app.py` does not use it). If `store_predictions()` is ever used, `confidence_score` should be `NULL` unless calibrated.
- **How we verified the fix:** Verified `0.85  # Placeholder confidence` at `students_mh_ml_pipeline.py:173` and confirmed `app.py` does not reference `store_predictions` or `ml_predictions`.
- **Lesson:** Never hardcode placeholder confidence/accuracy numbers into persisted database columns.

---

### M-07: `CGPA CHECK (0.0 to 4.0)` constraint assumes a 4-point scale
- **Where:** `students_mh_database_schema.sql` (`students.cgpa`, line 17) and `serenity-frontend/src/pages/CheckInPage.tsx`
- **What was wrong:** `students` enforces `CHECK(cgpa >= 0.0 AND cgpa <= 4.0)`. While this matches `students_mental_health_survey.csv` (`2.44–4.00`), students on a 10-point CGPA scale (common in India, where Tele-MANAS / `112` apply) cannot enter native 10-point values without conversion, and raw SQL inserts with `cgpa > 4.0` fail.
- **Why it matters / impact:** Out-of-range inputs are clamped to `4.0` in `ml_service.map_checkin_to_features()` or rejected by SQLite `CHECK` constraints if written to `students`.
- **How it was found:** Schema audit of `students_mh_database_schema.sql` alongside check-in UI inputs.
- **Root cause:** Schema constraint copied the survey dataset's 4.0 scale without noting scale assumptions or conversion.
- **Fix:** Labeled `0.0 – 4.0 scale (optional)` explicitly in `CheckInPage.tsx` (`9b149e2`) and documented it in `README.md` (`2224bde`).
- **How we verified the fix:** Verified `CHECK(cgpa >= 0.0 AND cgpa <= 4.0)` at `students_mh_database_schema.sql:17` and `0.0 – 4.0 scale` label in `CheckInPage.tsx`.
- **Lesson:** Make GPA scale explicit in both UI labels and database constraints.

---

### M-08: SQL views `student_complete_profile` and `high_risk_students` multiply rows on multi-record students
- **Where:** `students_mh_database_schema.sql` (lines 216–264)
- **What was wrong:** `student_complete_profile` `LEFT JOIN`s 6 child tables directly on `student_id`, and `high_risk_students` joins `ml_predictions` and `mental_health_assessments` on `student_id`. When a student has multiple assessments, support service logs, or predictions, joining across tables creates a Cartesian product per student.
- **Why it matters / impact:** Any `AVG` or `COUNT` query over these views silently double-counts students with longitudinal records.
- **How it was found:** Schema review + reproducible in-memory SQLite test (`backend/tests/test_view_row_multiplication.py`).
- **Root cause:** Joining multiple 1-to-many child tables without filtering each to its latest row or joining on shared date grain.
- **Fix:** Added reproducible test `backend/tests/test_view_row_multiplication.py` confirming the bug; documented in log (`backend/app.py` reads `serenity_checkins` rather than these views).
- **How we verified the fix:** `pytest backend/tests/test_view_row_multiplication.py -v` built an in-memory DB from `students_mh_database_schema.sql` and confirmed `1` row baseline expanded to `4` rows in `student_complete_profile` and `4` rows in `high_risk_students` when adding 1 assessment, 1 `support_services` row, and 1 `ml_predictions` row for `student_id = 1`.
- **Lesson:** Never join multiple 1-to-many tables on parent ID alone in analytical SQL views without deduplicating to latest-per-entity or matching dates.

---

### M-09: Rule-based `top_risk_factor` / `top_contributing_factor` presented alongside ML outputs
- **Where:** `backend/ml/pipeline.py` (`_identify_top_factor`) and `backend/services/ml_service.py` (`_select_top_contributing_factor`)
- **What was wrong:** Both functions pick the "top factor" using hand-written threshold rules (such as `Sleep_Quality == 'Poor'` or `Financial_Stress >= 4`) rather than per-prediction model attributions (e.g., SHAP values), even when returned alongside `"source": "random_forest"`.
- **Why it matters / impact:** Users and clinicians could mistake a hand-written rule for a model-derived per-row explanation.
- **How it was found:** Code review of `_identify_top_factor` and `_select_top_contributing_factor`.
- **Root cause:** Rule-based factor selection added to generate human-readable strings without computing per-row SHAP values at inference time.
- **Fix:** `model_status.json` (`usable: false`, commit `c80af73`) gates off the ML model so `/api/predict` returns `"source": "heuristic"` and `/api/feature-importance` returns `"kind": "scoring_weights"`; UI pages (`4113a04`) label scoring weights vs. model importance explicitly.
- **How we verified the fix:** `pytest backend/tests -v` verified `"source": "heuristic"` and `"kind": "scoring_weights"` under `usable=false`.
- **Lesson:** Distinguish clearly between per-instance model attributions, global feature importances, and rule-based highlights.

---

### M-10: `pd.get_dummies(..., drop_first=True)` zeroed out nominal features on single-row inference
- **Where:** Original `students_mh_ml_pipeline.py` (`DataProcessor.preprocess_features`, `fit=False`)
- **What was wrong:** Calling `pd.get_dummies(df, columns=Config.NOMINAL_FEATURES, drop_first=True)` on a 1-row DataFrame dropped the *only* category present in that single row, leaving all `Course_*`, `Gender_*`, `Relationship_Status_*`, and `Residence_Type_*` columns as `0`.
- **Why it matters / impact:** Single-student API predictions silently erased the user's `Relationship_Status` (treating `'Single'` identically to reference category `'In a Relationship'`).
- **How it was found:** Reading `DataProcessor.preprocess_features` before wiring `ml_service.py`.
- **Root cause:** Using `pd.get_dummies(drop_first=True)` at inference time instead of a fitted `OneHotEncoder`.
- **Fix:** Replaced in `dcb47ca` with `sklearn.preprocessing.OneHotEncoder(drop="first", handle_unknown="ignore")` fitted inside `ColumnTransformer`.
- **How we verified the fix:** `test_every_parameter_mapping_and_clamping` confirmed `Relationship_Status_Single == 1` and `Relationship_Status_Married == 0` on single-row input.
- **Lesson:** Never use `pd.get_dummies(drop_first=True)` for single-row inference; use a fitted `OneHotEncoder`.

---

### M-11: Missing `.pkl` model file in production caused silent heuristic fallback on Render
- **Where:** `render.yaml` / `backend/services/ml_service.py` vs. live Render URL `https://serenity-rres.onrender.com`
- **What was wrong:** After pushing `e44c4d1`, local tests returned `"source": "random_forest"`, but probing `https://serenity-rres.onrender.com/api/predict` and `/api/feature-importance` returned `"source": "heuristic"` and `7` items instead of `17` (observed during development; not re-verified after all subsequent commits unless checked in Task 4). That meant `student_mh_model.pkl` (which was gitignored) was absent in the production container. Cause: **likely** that Render's existing service build command in the Render dashboard did not execute `train_model.py` (`unverified` because Render build logs were not directly inspected).
- **Why it matters / impact:** Production silently behaved differently from local development without throwing an error.
- **How it was found:** Querying the deployed `/api/predict` and `/api/feature-importance` endpoints after pushing `e44c4d1`.
- **Root cause:** Assuming the production container had run `render.yaml`'s `buildCommand` without checking the deployed service response.
- **Fix:** Added `ensure_model_exists()` on Flask startup in commit `00f3168`, and updated `render.yaml` to run both `train_model.py` and `evaluate_models.py` (`c80af73`). Note: under `c80af73` (`usable: false`), production intentionally serves `"source": "heuristic"` because of `model_status.json`, not because the file is missing.
- **How we verified the fix:** Observed `17` feature items (`CGPA: 0.2173`) and `"source": "random_forest"` on `https://serenity-rres.onrender.com` after `00f3168` during development (earlier build; see Task 4 check for current `main` status).
- **Lesson:** Always verify the deployed environment directly after pushing, and distinguish intentional gating from missing-artifact fallback.

---

### M-12: `OrdinalEncoder(unknown_value=0)` collided with binary category `"No"` (`0`)
- **Where:** `backend/ml/pipeline.py` (`build_preprocessor`)
- **What was wrong:** During the Task 1 refactor to `ColumnTransformer`, binary `OrdinalEncoder(categories=[["No", "Yes"]], unknown_value=0)` raised `ValueError: The used value for unknown_value 0 is one of the values already used for encoding the seen categories.`
- **Why it matters / impact:** Training and auto-training crashed on startup until fixed.
- **How it was found:** Immediately running `python backend/ml/train_model.py` and `unittest` after editing `pipeline.py`.
- **Root cause:** `OrdinalEncoder` requires `unknown_value` to fall outside `[0, n_categories - 1]`.
- **Fix:** Changed `unknown_value=0` to `unknown_value=-1` in `backend/ml/pipeline.py` (commit `dcb47ca`).
- **How we verified the fix:** `train_model.py` completed cleanly and `pytest` passed.
- **Lesson:** Always run training and tests immediately after changing encoder parameters.

---

### M-13: Frontend presented check-in scores as ML/model outputs without source attribution or crisis resources
- **Where:** `serenity-frontend/src/pages/DashboardPage.tsx`, `StoryPage.tsx`, `TherapistDashboardPage.tsx`, `CheckInPage.tsx`
- **What was wrong:** Before commit `4113a04`, UI subtitles read `"Behavioral vs narrative contributions based on the model"`, `"which patterns the model weighs most heavily"`, and `"Model version: students_mh_ml_pipeline v1.0"` even when scores came from the weighted heuristic; the 6 optional check-in fields weren't marked as history-only; and pages lacked crisis helpline contacts.
- **Why it matters / impact:** Users and counselors could overestimate clinical validity or miss crisis support links when in distress.
- **How it was found:** UI honesty audit against the `model_status.json` (`usable: false`) gating verdict.
- **Root cause:** Frontend copy assumed an always-active ML model and did not read `source` or `kind` from the backend API.
- **Fix:** Added `src/config/supportResources.ts` (Tele-MANAS `14416` or `1-800-891-4416`, `112`), `<SupportDisclaimer />`, score source labels (`scoreSourceLabel`), dynamic `"Scoring weights"` vs `"Model feature importance"` titles, and `"optional — saved to history only"` labels on `CheckInPage.tsx` (commits `9b149e2`, `4113a04`).
- **How we verified the fix:** `npm run build` succeeded (`7.54s`) and `TestFlaskAPI` verified `/api/predict` (`source`) and `/api/feature-importance` (`kind`).
- **Lesson:** Surface the actual scoring mechanism and clear non-clinical boundaries in the UI.

---

### M-14: Visible `TODO_COLLEGE_COUNSELING_CONTACT` placeholder rendered to users
- **Where:** `serenity-frontend/src/config/supportResources.ts`, `serenity-frontend/src/components/ui/SupportDisclaimer.tsx`
- **What was wrong:** Commit `4113a04` set `COLLEGE_COUNSELING_CONTACT = 'TODO_COLLEGE_COUNSELING_CONTACT'` and rendered that raw placeholder string in the UI list shown to end users.
- **Why it matters / impact:** Displaying an unfinished `TODO_*` string undermines trust in a safety disclaimer.
- **How it was found:** Post-commit code and UI review.
- **Root cause:** Rendering the college contact row unconditionally instead of filtering out empty or `TODO`-prefixed values.
- **Fix:** Set `COLLEGE_COUNSELING_CONTACT = ''` by default and added `getVisibleSupportResources()` to omit the row whenever empty or starting with `"TODO"` (commit `5d0a5dc`).
- **How we verified the fix:** Node unit tests (`serenity-frontend/tests/supportResources.test.mjs`, 3/3 passed) confirmed no `TODO` string renders by default or for `TODO*` strings, while a real contact renders in position 3.
- **Lesson:** Never render developer `TODO` placeholders in user-facing UI; hide optional rows until populated.

---

### M-15: Pre-existing TypeScript errors hidden because `build` skipped `tsc`
- **Where:** `serenity-frontend/src/App.tsx`, `Button.tsx`, `LoginPage.tsx`, `RegisterPage.tsx`, `services/api.ts`, `package.json`
- **What was wrong:** Commits `128657b` and `854ec88` changed `"build": "tsc && vite build"` to `"vite build"`, hiding 6 TypeScript errors (`initialized` unused in `App.tsx`, `ButtonHTMLAttributes` vs. `HTMLMotionProps<'button'>` in `Button.tsx`, missing `type FormEvent` under `verbatimModuleSyntax` in `LoginPage.tsx`/`RegisterPage.tsx`, and plain-object assignment to `AxiosHeaders` in `api.ts:12`).
- **Why it matters / impact:** `npm run lint` (`tsc --noEmit`) failed with non-zero exit code, masking type regressions.
- **How it was found:** Running `npm run lint` in `serenity-frontend/`.
- **Root cause:** Skipping `tsc` in the build script instead of fixing the underlying type mismatches.
- **Fix:** Fixed all 5 files cleanly without `@ts-ignore` or `any` (`HTMLMotionProps<'button'>`, `type FormEvent`, `config.headers.set(...)`, removing unused `initialized`) in commit `ff82937`. (`package.json` build script kept untouched pending user approval.)
- **How we verified the fix:** `npm run lint` (`tsc --noEmit`) exited with code `0` and `npm run build` (`vite build`) exited with code `0`.
- **Lesson:** Fix type errors at their root cause rather than bypassing `tsc` in build scripts.
