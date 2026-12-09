# Serenity Interview Stories (STAR Format)

### How I Worked
This project is my student portfolio project. I made the product, methodology, and safety decisions, set the goals and acceptance criteria, and reviewed and verified every change; the code, refactoring, and scripts were implemented with an AI coding agent (Antigravity) working under my direction. Where something could not be independently verified (such as Render's internal dashboard build logs), I state that plainly.

---

### Story 1: Discovering Our ML Model Had No Meaningful Out-of-Sample Signal (Baseline & Evidence-Based Gating)

**Headline:** *I directed an evaluation comparing our Random Forest against dummy and linear baselines, proved the dataset lacked meaningful predictive signal, and gated the ML path behind an automatic fallback to a transparent formula.*

- **Situation:** In Serenity, a `RandomForestRegressor` trained on 7,022 student survey rows showed a training $R^2$ of `0.576`, which looked promising on paper, yet it had never been benchmarked against a constant baseline.
- **Task:** I wanted to know whether the model actually learned generalizable stress signal or only memorized training noise, and ensure the live app never served misleading predictions.
- **Action:** I directed the AI coding agent to build `backend/ml/evaluate_models.py` comparing 8 models (`DummyRegressor` mean and median, `LinearRegression`, `RidgeCV`, `LassoCV`, regularized and current `RandomForest`, and `HistGradientBoosting`) with 5-fold CV and 1,000-sample bootstrap 95% confidence intervals on test MAE differences (`016223a`). Based on those results, I had the agent add `backend/ml/model_status.json` gating (`c80af73`): the trained model only serves predictions when its CV MAE beats `Dummy (mean)` by $\ge 5\%$ and test $R^2 > 0.05$. I reviewed the report, gating threshold, and test outputs.
- **Result:** `Dummy (mean)` achieved test MAE `0.1483` (`R² = -0.0001`), while `RandomForest (current)` got test MAE `0.1490` (`R² = -0.0006`, 95% BootCI `[-0.0036, +0.0023]`). The best candidate (`LassoCV`) reached test $R^2 = 0.0292$ (test MAE `0.1477`, 95% BootCI `[-0.0013, +0.0029]`) — small and not meaningfully above the baseline. Because `usable` evaluated to `false`, the API routes to the weighted heuristic (`"source": "heuristic"`).

**Exact numbers (`backend/ml/reports/model_evaluation.json` & `backend/ml/model_status.json`):**
- Before: `RandomForest (current)` Train MAE `0.0958`, Train $R^2$ `0.5759`, Test MAE `0.1490`, Test $R^2$ `-0.0002` (pre-leakage-fix, no baseline checked).
- After (`016223a` / `c80af73`): `Dummy (mean)` Test MAE `0.1483` vs. `RandomForest (current)` Test MAE `0.1490` (`R² = -0.0006`); `LassoCV` Test MAE `0.1477` (`R² = +0.0292`); `usable: false`.

**Follow-up Q&A:**
1. *Why not tune hyperparameters harder to beat the baseline?*
   We checked Pearson/Spearman correlations on the training split (all numeric correlations between `-0.0051` and `+0.0229`) and tested linear, regularized (`RidgeCV`, `LassoCV`), and gradient-boosted (`HistGradientBoosting`) models. Every bootstrap 95% CI crossed zero, showing the limit is in the data rather than tuning.
2. *Isn't falling back to a heuristic a step backward?*
   No—shipping an overfit model that fails to beat a mean baseline while calling it an ML prediction is worse than using an explicit, auditable formula. Keeping `model_status.json` means a future model trained on better data can activate automatically only if it passes the bar.

**Can I explain it?**
- `backend/ml/evaluate_models.py`: `_build_candidate_models`, `_bootstrap_mae_diff_ci`, `run_evaluation`, `write_model_status`
- `backend/ml/model_status.json`: `usable`, `rule` (`min_cv_mae_improvement_ratio: 0.05`, `min_test_r2: 0.05`)
- `backend/services/ml_service.py`: `get_model_status`, `predict_stress`, `get_feature_importance`

---

### Story 2: Catching and Fixing Pre-Split Preprocessing Leakage

**Headline:** *During a code review, we caught train-test data leakage from computing imputation statistics before splitting, and refactored preprocessing into a leak-free `ColumnTransformer`.*

- **Situation:** In `backend/ml/pipeline.py`, `MentalHealthPredictor.train()` originally ran `preprocess_features(df, fit=True)` on all 7,022 survey rows before calling `train_test_split()`.
- **Task:** Isolate training, validation, and test splits strictly so no held-out distribution statistics leak into training or evaluation, while preserving artifact compatibility with `ml_service.py`.
- **Action:** I directed the AI agent to move splitting ahead of preprocessing (`split_raw_data(df)`) and replace manual pandas fills with a scikit-learn `ColumnTransformer` (`SimpleImputer`, `OrdinalEncoder`, `OneHotEncoder(drop="first")`) fitted only on `X_train` and wrapped in a `Pipeline` for 5-fold CV (`dcb47ca`). I also required a pytest test (`test_imputers_fitted_on_training_split_only` in `726d1eb`) proving fitted imputer medians equal `X_train` medians rather than full-dataset medians, and reviewed the diff and test output.
- **Result:** Training-split defaults shifted cleanly (`CGPA` median from `3.50` to `3.49`, `Residence_Type` mode from `On-Campus` to `Off-Campus`), eliminating leakage and fixing a `pd.get_dummies(drop_first=True)` bug that zeroed out nominal dummies on 1-row API calls.

**Exact numbers:**
- Before: Full-dataset `CGPA` median `3.50` and `Residence_Type` mode `On-Campus` leaked into validation/test; single-row `Relationship_Status='Single'` encoded `Relationship_Status_Single` as `0`.
- After (`dcb47ca`, `726d1eb`): Fitted imputer uses `X_train` median (`3.49`) and mode (`Off-Campus`); synthetic leakage test verified `fitted_cgpa_median == train_only_median != full_data_median`; all backend pytest cases pass.

**Follow-up Q&A:**
1. *Why did single-row `pd.get_dummies(drop_first=True)` fail?*
   On a 1-row DataFrame, `drop_first=True` drops the only category present in that row, setting every dummy column to zero. Using a fitted `OneHotEncoder` fixes single-row transforms.
2. *Did fixing the leakage change the model's test R²?*
   Barely (`-0.0002` to `-0.0006` for `RandomForest (current)`), because the survey features had almost no signal to begin with—which confirmed why we needed both the pipeline fix and the baseline check.

**Can I explain it?**
- `backend/ml/pipeline.py`: `split_raw_data`, `build_preprocessor`, `DataProcessor.preprocess_features`, `MentalHealthPredictor.train`
- `backend/tests/test_ml_service.py`: `test_imputers_fitted_on_training_split_only`, `test_every_parameter_mapping_and_clamping`

---

### Story 3: Uncovering an Unnoticed Production Fallback on Live Render

**Headline:** *Testing the live Render deployment after a push revealed that production had silently fallen back to the heuristic because the `.pkl` model file was absent.*

- **Situation:** After pushing the initial ML integration (`e44c4d1`), local tests returned `"source": "random_forest"` and `17` grouped feature importances. Because the 3.34 MB `.pkl` artifact was gitignored, `render.yaml` relied on `buildCommand` to train it during deploy.
- **Task:** Verify what the live production URL (`https://serenity-rres.onrender.com`) actually served instead of assuming local tests matched production.
- **Action:** When we queried the live Render `/api/predict` and `/api/feature-importance` endpoints after `e44c4d1`, production returned `"source": "heuristic"` and `7` items instead of `17`—showing the `.pkl` file was missing in production (likely because Render's existing dashboard build command did not run `train_model.py`, though Render's build logs were not inspected, so the exact cause is unverified). To ensure the `.pkl` file is always built when missing and the survey CSV exists, I directed the agent to add `ensure_model_exists()` on Flask startup (`00f3168`), and later updated `render.yaml` to run both `train_model.py` and `evaluate_models.py` (`c80af73`).
- **Result:** Re-checking `https://serenity-rres.onrender.com` after `00f3168` (observed during development; not re-verified against later commits) confirmed `/api/feature-importance` returned `17` items (`CGPA / academic standing: 0.2173`) and `/api/predict` returned `"source": "random_forest"`. Once `c80af73` added `model_status.json` gating (`usable: false`), intentional heuristic routing replaced accidental missing-file fallback.

**Exact numbers (observed during development on `e44c4d1` and `00f3168`, before later commits):**
- On `e44c4d1` (Render live check): `/api/feature-importance` returned `7` items; `/api/predict` returned `"source": "heuristic"`.
- On `00f3168` (Render live check): `/api/feature-importance` returned `17` items (`CGPA / academic standing: 0.2173`); `/api/predict` returned `"source": "random_forest"`.

**Follow-up Q&A:**
1. *Why not just commit the `.pkl` file to git?*
   Binary scikit-learn pickles bloat repo history and break across minor scikit-learn/Python version differences between Windows dev machines and Render's Linux environment.
2. *How do you prevent silent fallbacks from going unnoticed?*
   Expose `"source"` and `"kind"` in API responses and verify the live deployed endpoint directly, not only localhost.

**Can I explain it?**
- `backend/services/ml_service.py`: `ensure_model_exists`, `get_model`, `predict_stress`
- `backend/app.py`: `create_app` calling `ensure_model_exists()`
- `render.yaml`: `buildCommand` and `startCommand`

---

### Story 4: Finding Cartesian Row Multiplication in SQL Analytical Views

**Headline:** *Writing an automated in-memory SQLite test proved that joining multiple 1-to-many tables in two schema views multiplied rows 4x for a single longitudinal student.*

- **Situation:** `students_mh_database_schema.sql` defines `student_complete_profile` and `high_risk_students` by joining `students` with child tables (`mental_health_assessments`, `lifestyle_factors`, `social_factors`, `support_services`, `ml_predictions`). On the initial 7,022 single-snapshot records, `COUNT(*) FROM student_complete_profile` equaled `7,022`, hiding the join bug.
- **Task:** Verify whether those views remain accurate when a student has multiple assessments or predictions across different dates.
- **Action:** I directed the agent to write a reproducible pytest (`backend/tests/test_view_row_multiplication.py`) that builds an in-memory SQLite database from `students_mh_database_schema.sql`, verifies `1` row per view on a single snapshot for `student_id = 1`, inserts 1 extra assessment, 1 extra `support_services` row, and 1 extra `ml_predictions` row, and asserts the resulting view counts. I reviewed the SQL views and test results.
- **Result:** Both `student_complete_profile` and `high_risk_students` multiplied `student_id = 1` from `1` row to **`4` rows** ($2 \times 2$ Cartesian join), proving aggregate queries over those views would double-count longitudinal users. We verified `backend/app.py` writes to `serenity_checkins` rather than querying those views, and logged the schema bug (`M-08`).

**Exact numbers (`backend/tests/test_view_row_multiplication.py`):**
- Single-snapshot rows for `student_id = 1`: `student_complete_profile = 1`, `high_risk_students = 1`.
- Multi-record rows for `student_id = 1` (2 assessments, 2 `support_services`, 2 `ml_predictions`): `student_complete_profile = 4`, `high_risk_students = 4`.

**Follow-up Q&A:**
1. *How would you fix those views if the web app ever queried them?*
   Join daily tables on `(student_id, date)` or pre-filter each 1-to-many child table to its latest record via `ROW_NUMBER() OVER (PARTITION BY student_id ORDER BY created_at DESC) = 1` before joining.
2. *Why didn't this break the live app today?*
   We confirmed `backend/app.py` stores and aggregates check-ins in a separate flat `serenity_checkins` table rather than reading those survey views.

**Can I explain it?**
- `students_mh_database_schema.sql`: `student_complete_profile` and `high_risk_students` `CREATE VIEW` definitions
- `backend/tests/test_view_row_multiplication.py`: `TestSQLViewRowMultiplication.test_views_multiply_rows_for_multi_record_student`
- `backend/app.py`: `serenity_checkins` queries in `stress_trend` and `checkin_breakdown`

---

### Story 5: Replacing Overclaimed "AI Model" UI Copy with Honest Attribution and Safety Resources

**Headline:** *After gating our ML model off, we audited the React frontend to replace misleading model copy with transparent formula attribution and verified crisis resources.*

- **Situation:** Even with the backend gated to the weighted heuristic, the React UI still displayed subtitles like `"Behavioral vs narrative contributions based on the model"`, `"Model version: students_mh_ml_pipeline v1.0"`, showed 6 optional sliders without clarifying they didn't change the heuristic score, and later exposed a visible `TODO_COLLEGE_COUNSELING_CONTACT` placeholder (`4113a04`).
- **Task:** Make the frontend completely honest about what drives each score, hide unfinished placeholders, fix pre-existing TypeScript errors hidden by skipping `tsc`, and surface clear non-clinical disclaimers.
- **Action:** Under my direction and review, the agent wired `"source"` and `"kind"` into Zustand and the UI (`4113a04`), marked the 6 optional check-in steps as `"saved to history only"` (`9b149e2`), centralized support contacts (`Tele-MANAS` `14416` / `1-800-891-4416`, `112`) and added `getVisibleSupportResources()` to omit empty/`TODO` contacts with unit tests (`5d0a5dc`), and fixed all 6 pre-existing `tsc --noEmit` errors across `App.tsx`, `Button.tsx`, `LoginPage.tsx`, `RegisterPage.tsx`, and `api.ts` without `@ts-ignore` or `any` (`ff82937`).
- **Result:** The UI accurately labels `"Score from a transparent weighted check-in formula"` and `"Scoring weights"`, renders zero `TODO` strings, and passes `npm run lint` (`tsc --noEmit` exit `0`), `npm run build` (`vite build` `6.55s`), and `supportResources.test.mjs` (`3/3` passed).

**Exact numbers:**
- `/api/feature-importance` when gated: `7` explicit weights summing to `1.00` (`kind: "scoring_weights"`).
- `tsc --noEmit`: `6` pre-existing errors reduced to `0` (`ff82937`); `supportResources.test.mjs`: `3/3` passed (`5d0a5dc`).

**Follow-up Q&A:**
1. *Why keep the 6 optional check-in inputs if they don't change today's score?*
   Only with explicit `"optional — saved to your check-in history only"` labels so users are never misled, while preserving longitudinal check-in data if a validated model is trained later.
2. *Why centralize helpline numbers in one config file?*
   So campus contacts and helpline numbers can be updated and re-verified in a single location (`supportResources.ts`) without editing React components.

**Can I explain it?**
- `serenity-frontend/src/config/supportResources.ts`: `COLLEGE_COUNSELING_CONTACT`, `getVisibleSupportResources`, `scoreSourceLabel`
- `serenity-frontend/src/components/ui/SupportDisclaimer.tsx` & `tests/supportResources.test.mjs`
- `serenity-frontend/src/pages/DashboardPage.tsx`, `StoryPage.tsx`, `TherapistDashboardPage.tsx`, `CheckInPage.tsx`
- `serenity-frontend/src/services/api.ts`: Axios v1 `config.headers.set(...)` fix; `Button.tsx`: `HTMLMotionProps<'button'>`

---

### What I Would Do Next
1. **Collect longitudinal check-in data with validated outcomes:** Replace the unverified cross-sectional survey CSV with consented student check-ins paired with brief validated scales (e.g., PSS-4 or PHQ-2/GAD-2 with proper oversight) and re-run `evaluate_models.py` before enabling ML predictions.
2. **Add a real college counseling contact (if approved):** Populate `COLLEGE_COUNSELING_CONTACT` in `serenity-frontend/src/config/supportResources.ts` once verified.
3. **Restore `tsc` in the frontend build script (if approved):** Confirm Vercel's Node/TypeScript environment and restore `"build": "tsc && vite build"` in `serenity-frontend/package.json`.
4. **Fix the normalized SQL views & legacy `store_predictions()` (`0.85`)** if the normalized tables in `students_mh_database_schema.sql` are ever wired into the web backend.

### Honest Limitations
- Serenity is a **student project** for self-reflection, **not** a clinical or diagnostic tool.
- The public survey dataset (`students_mental_health_survey.csv`, 7,022 rows) is of unverified origin and shows no meaningful predictive signal (`LassoCV` best test $R^2 = 0.0292$; `RandomForest` test $R^2 = -0.0006$).
- The active heuristic weights (`0.28 / 0.22 / 0.15 / 0.12 / 0.10 / 0.08 / 0.05`) are author-chosen product weights and are **not clinically validated**.
- The college counseling row is currently hidden by default because no verified campus counseling contact has been configured yet, and helpline numbers must be re-verified periodically.
