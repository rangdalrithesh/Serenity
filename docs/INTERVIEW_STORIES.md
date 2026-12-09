# Serenity Interview Stories (STAR Format)

Honest, plain-language engineering stories grounded directly in measured metrics and commits in this repository.

---

### Story 1: Discovering My ML Model Performed No Better Than Predicting the Mean (Baseline & Evidence-Based Gating)

**Headline:** *I built a model evaluation harness that proved our Random Forest had zero out-of-sample predictive signal, so I gated it off behind an automatic fallback to a transparent heuristic.*

- **Situation:** In my student wellness web app (Serenity), a `RandomForestRegressor` trained on 7,022 student survey rows showed a training $R^2$ of `0.576`, which initially looked decent. However, its test MAE was `0.1490` and we had never compared it against a dummy baseline.
- **Task:** I needed to check whether the model was learning real patterns or memorizing noise, and make sure the live app never served misleading predictions.
- **Action:** I wrote `backend/ml/evaluate_models.py` comparing 8 models (`DummyRegressor` mean/median, `LinearRegression`, `RidgeCV`, `LassoCV`, regularized and current `RandomForest`, and `HistGradientBoosting`) using 5-fold CV and 1,000-sample bootstrap confidence intervals on the test MAE difference. Then I added `model_status.json` gating in `ml_service.py` (`c80af73`): the ML model only serves predictions if its CV MAE beats the mean baseline by at least 5% and test $R^2 > 0.05$.
- **Result:** The mean baseline got test MAE `0.1483` (`R² = -0.0001`), while the Random Forest got `0.1490` (`R² = -0.0006`, bootstrap 95% CI `[-0.0036, +0.0023]`). Even the best model (`LassoCV`) only reached test $R^2 = 0.0292$. Because `usable` evaluated to `false`, the API now transparently routes to the weighted heuristic (`"source": "heuristic"`) and labels chart weights honestly.

**Exact numbers:**
- Before: `RandomForest (current)` Train MAE `0.0958`, Train $R^2$ `0.5759`, Test MAE `0.1490`, Test $R^2$ `-0.0002` (no baseline checked).
- After: `Dummy (mean)` Test MAE `0.1483` vs. `RandomForest (current)` Test MAE `0.1490` (`R² = -0.0006`); `LassoCV` Test MAE `0.1477` (`R² = +0.0292`); gating set `usable: false`.

**Follow-up Q&A:**
1. *Why not tune hyperparameters harder to beat the baseline?*
   I checked Pearson/Spearman correlations and tried linear, regularized (`RidgeCV`, `LassoCV`), and tree-boosting models (`HistGradientBoosting`). Numeric correlations with the target were all around `-0.01` to `+0.02`, and every bootstrap CI crossed zero. You can't tune signal out of features that don't carry it.
2. *Isn't throwing away ML a step backward?*
   No—shipping a zero-signal model and calling it "AI prediction" is worse than using a simple, auditable formula. Keeping the pipeline gated behind `model_status.json` means if we later collect better longitudinal data, the model automatically activates once it earns its keep.

---

### Story 2: Catching and Fixing Pre-Split Preprocessing Leakage

**Headline:** *I found train-test data leakage where imputation medians and modes were computed before splitting, and refactored preprocessing into a leak-free `ColumnTransformer`.*

- **Situation:** While auditing `backend/ml/pipeline.py`, I noticed `MentalHealthPredictor.train()` called `preprocess_features(df, fit=True)` on all 7,022 survey rows before calling `train_test_split()`.
- **Task:** Fix the preprocessing pipeline so validation and test splits stay strictly isolated, while keeping the saved artifact compatible with our inference service.
- **Action:** In commit `dcb47ca`, I moved `split_raw_data(df)` ahead of preprocessing and replaced manual pandas fills with a scikit-learn `ColumnTransformer` (`SimpleImputer`, `OrdinalEncoder`, and `OneHotEncoder(drop="first")`) fitted solely on `X_train`. I also wrapped `ColumnTransformer` inside a `Pipeline` for 5-fold CV so each CV fold fits its own imputers, and wrote a pytest test (`test_imputers_fitted_on_training_split_only` in `726d1eb`) asserting that fitted imputer statistics equal the training split's median rather than the full dataset's median.
- **Result:** Training-split defaults shifted cleanly (`CGPA` median from `3.50` to `3.49`, `Residence_Type` mode from `On-Campus` to `Off-Campus`), eliminating leakage and fixing a `pd.get_dummies(drop_first=True)` bug that previously zeroed out one-hot columns on single-row API predictions.

**Exact numbers:**
- Before: Full-dataset `CGPA` median `3.50` and `Residence_Type` mode `On-Campus` leaked into `X_val` / `X_test`; single-row inference set `Relationship_Status_Single` to `0` instead of `1`.
- After: Fitted imputer uses `X_train` median (`3.49`) and mode (`Off-Campus`); synthetic leakage test verified `fitted_median == train_median != full_median`; all 8 pytest tests pass.

**Follow-up Q&A:**
1. *Why did single-row `pd.get_dummies(drop_first=True)` fail?*
   With one row, `drop_first=True` sees only one category in that row and drops it, leaving all dummy columns zero. Switching to a fitted `OneHotEncoder` fixes that completely.
2. *Did fixing the leakage change the final test R²?*
   Only slightly (`-0.0002` to `-0.0006`), because the underlying dataset signal was already near zero—which reinforced why we needed both fixes.

---

### Story 3: Uncovering an Unnoticed Production Fallback on Live Render

**Headline:** *After deploying an ML backend update, live endpoint testing caught that production was silently falling back to the heuristic because the `.pkl` file wasn't being built on Render.*

- **Situation:** After pushing my initial ML integration (`e44c4d1`), all local unit tests and local browser checks passed with `"source": "random_forest"`. Because the 3.34 MB `.pkl` model was gitignored, `render.yaml` relied on `buildCommand` to train it during deployment.
- **Task:** Verify that the live Render deployment (`https://serenity-rres.onrender.com`) actually served the updated endpoint behavior rather than assuming local passes meant production worked.
- **Action:** I queried the live Render `/api/predict` and `/api/feature-importance` endpoints and saw `"source": "heuristic"` and 7 items instead of 17—meaning Render's dashboard build command hadn't executed `train_model.py`. In commit `00f3168`, I added `ensure_model_exists()` on Flask startup to train/save the artifact in ~1.5 seconds if missing, and later updated `render.yaml` to run both `train_model.py` and `evaluate_models.py` (`c80af73`).
- **Result:** Re-checking live Render after deploy confirmed the startup path worked (`FI count: 17`, `"source": "random_forest"` before gating was enabled). Once Task 3's honest gating landed (`c80af73`), production intentionally switched to `"source": "heuristic"` via `model_status.json`, not by accident.

**Exact numbers:**
- Before (`e44c4d1` on Render): `GET /api/feature-importance` returned `7` items; `POST /api/predict` returned `"source": "heuristic"` silently.
- After (`00f3168` on Render): `GET /api/feature-importance` returned `17` items (`CGPA: 0.2173`); `POST /api/predict` returned `"source": "random_forest"`.

**Follow-up Q&A:**
1. *Why didn't you just commit the `.pkl` file?*
   Committing binary sklearn pickles bloats git history and breaks whenever scikit-learn versions differ between my Windows laptop and Render's Linux container. Generating it in the target environment avoids version-skew failures.
2. *How do you prevent silent fallbacks in the future?*
   Expose `"source"` in the API payload and verify the live deployed endpoint as part of done, not just localhost.

---

### Story 4: Discovering Cartesian Row Multiplication in SQL Analytical Views

**Headline:** *Testing our SQLite schema with realistic longitudinal student records revealed a 4x row-multiplication bug in two database views.*

- **Situation:** Serenity's `students_mh_database_schema.sql` includes views `student_complete_profile` and `high_risk_students` that join `students` with multiple child tables (`mental_health_assessments`, `lifestyle_factors`, `social_factors`, `support_services`, `ml_predictions`). On the initial 7,022 single-snapshot rows, `COUNT(*) FROM student_complete_profile` equaled `7,022`, hiding any bug.
- **Task:** Verify whether the views stay accurate if a student logs more than one assessment or prediction over time.
- **Action:** On a temporary copy of `students_mental_health.db`, I inserted 1 additional assessment, 1 additional `support_services` row, and 2 `ml_predictions` rows for `student_id = 1`, then queried both views.
- **Result:** Both `student_complete_profile` and `high_risk_students` returned **4 rows** for that single student (a $2 \times 2$ Cartesian join across child tables), proving any `AVG` or `COUNT` query on those views would overcount longitudinal users. I documented this in `docs/ENGINEERING_LOG.md` (`M-08`) and verified the live Flask app writes check-ins to `serenity_checkins` rather than querying those views.

**Exact numbers:**
- Single-snapshot DB: `students` = `7,022`, `student_complete_profile` = `7,022` (1:1 masked the bug).
- Multi-record test for `student_id=1` (2 assessments × 2 support/prediction rows): `student_complete_profile` = `4` rows, `high_risk_students` = `4` rows.

**Follow-up Q&A:**
1. *How would you fix those SQL views if you used them in production?*
   Join on `(student_id, date)` where tables share daily grain, or pre-aggregate each child table to its latest row using `ROW_NUMBER() OVER (PARTITION BY student_id ORDER BY created_at DESC) = 1` before joining.
2. *Why didn't it break the live app?*
   Because `backend/app.py` reads and writes a flat `serenity_checkins` table rather than the normalized survey views—which I verified directly in `app.py`.

---

### Story 5: Replacing Misleading "AI Model" Copy with Honest UI & Safety Boundaries

**Headline:** *When evaluation showed our ML model had no usable signal, I audited the frontend so users see the exact scoring method, chart type, and real crisis resources.*

- **Situation:** Even after gating the Random Forest off on the backend, the React frontend still displayed labels like `"Behavioral vs narrative contributions based on the model"`, `"Model version: students_mh_ml_pipeline v1.0"`, and showed optional check-in sliders without explaining they didn't change the heuristic score.
- **Task:** Align every frontend page (`CheckInPage`, `StoryPage`, `DashboardPage`, `TherapistDashboardPage`) with what the backend actually computes, and add clear non-clinical disclaimers and verified support resources.
- **Action:** In commits `9b149e2` and `4113a04`, I wired the API's `"source"` and `"kind"` fields into the Zustand store and charts so the UI dynamically displays `"Score from a transparent weighted check-in formula"` and `"Scoring weights"` when `usable=false`, marked the 6 extra check-in fields as `"optional — saved to history only"`, and centralized support resources (Tele-MANAS `14416` / `1-800-891-4416`, `112`, and a `TODO_COLLEGE_COUNSELING_CONTACT` placeholder) in one config file (`supportResources.ts`).
- **Result:** Users and counselors are no longer misled into thinking an unvalidated heuristic is an ML prediction, and the production `vite build` passes cleanly (`6.87s`).

**Exact numbers:**
- Backend `/api/feature-importance` switched from 17 RF importances (`kind: "model_importance"`) to 7 explicit scoring weights (`kind: "scoring_weights"`, summing to `1.00`).
- Frontend `vite build` succeeded in `6.87s`.

**Follow-up Q&A:**
1. *Why keep the 6 optional check-in fields in the UI if they don't affect the score?*
   Only with explicit `"optional, saved to history only"` labeling—so users aren't misled, while the app still captures richer longitudinal check-ins if we later train on real user data.
2. *Why put crisis numbers in a single config file?*
   So numbers like the college counseling placeholder can be updated and re-verified in one place without hunting across React pages.

---

### What I Would Do Next
1. **Collect longitudinal check-in data with validated labels:** Instead of training on a cross-sectional public CSV (`students_mental_health_survey.csv`) with zero correlation to daily check-ins, collect consented longitudinal check-ins paired with brief validated scales (e.g., PSS-4 or PHQ-2/GAD-2 with IRB/ethics oversight) and re-run `evaluate_models.py` before ever enabling ML scoring.
2. **Fix the pre-existing `tsc --noEmit` errors in untouched frontend files** (`App.tsx`, `Button.tsx`, `LoginPage.tsx`, `RegisterPage.tsx`, `api.ts`) so `npm run lint` passes with exit code 0 instead of being skipped in build.
3. **Fix the normalized SQL views (`student_complete_profile`, `high_risk_students`) and legacy `store_predictions()` (`0.85` placeholder)** if the normalized survey tables are ever connected to the web API.

### Honest Limitations
- Serenity is a **student project** for self-reflection, **not** a clinical or diagnostic tool.
- The public dataset (`students_mental_health_survey.csv`, 7,022 rows) is of unverified origin and shows essentially no predictive signal for the composite target (`LassoCV` best test $R^2 = 0.0292$; `RandomForest` test $R^2 = -0.0006$).
- The active heuristic weights (`0.28 / 0.22 / 0.15 / 0.12 / 0.10 / 0.08 / 0.05`) are author-chosen product weights and are **not clinically validated**.
- The college counseling contact in `serenity-frontend/src/config/supportResources.ts` is still a placeholder (`TODO_COLLEGE_COUNSELING_CONTACT`) awaiting a real campus contact, and helpline numbers must be re-verified periodically.
