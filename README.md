## SERENITY – Mental Health Awareness Frontend & Gemini Backend

### Frontend (Vite + React + TS)

- **Install & run**
  - `cd serenity-frontend`
  - Copy env: `cp .env.example .env` and adjust `VITE_API_BASE_URL` to your backend (e.g. `http://localhost:8000`)
  - `npm install`
  - `npm run dev`

- **Tech**
  - Vite + React + TypeScript
  - Tailwind CSS (pastel gradients, glassmorphism)
  - Framer Motion (page and card animations)
  - React Router, Axios, Zustand, Recharts, Heroicons/Lucide

- **Key structure**
  - `src/App.tsx`: Routes and layout shell
  - `src/pages/*`: `LandingPage`, `LoginPage`, `RegisterPage`, `DashboardPage`, `CheckInPage`, `StoryPage`, `TherapistDashboardPage`
  - `src/services/api.ts`: REST API wrapper (auth, check-in, prediction, story)
  - `src/services/geminiService.ts`: Frontend helper that calls `/api/story/generate` and falls back to safe templates
  - `src/store/useAppStore.ts`: Global Zustand store (user, token, stress score, feature importance, check-in data)

### Backend Gemini Integration (Flask)

- **Files**
  - `backend/services/gemini_service.py`: Flask blueprint exposing `POST /api/story/generate`
  - `backend/.env.example`: Gemini configuration

- **Setup**
  - `cd backend`
  - Create and activate a virtualenv
  - `pip install flask google-generativeai python-dotenv`
  - Copy env: `cp .env.example .env` and set `GEMINI_API_KEY`
  - In your Flask app:
    ```python
    from flask import Flask
    from services.gemini_service import gemini_bp

    app = Flask(__name__)
    app.register_blueprint(gemini_bp)
    ```

### Story Flow

1. Student completes multi-step check-in on `CheckInPage`.
2. Frontend calls:
   - `POST /api/checkin`
   - `POST /api/predict` → `{ final_score, top_contributing_factor, risk_level, source }`
3. Frontend then calls `POST /api/story/generate` via `generateSupportiveStory` helper.
4. `StoryPage` shows animated penguin story + reflection question and saves responses with `POST /api/story-response`.

---

### Machine Learning Model, Evaluation & Limitations

> **Disclaimer:** Serenity is a student project built for wellness awareness and educational purposes. It uses a public student mental health survey dataset of unverified origin, is **not** a clinical or diagnostic tool, and does not replace professional care.

#### Training & Evaluation Commands
The trained `.pkl` artifact (`backend/ml/student_mh_model.pkl`) is excluded from git via `backend/.gitignore`. To train, evaluate all candidate models, and regenerate `backend/ml/model_status.json` and `backend/ml/reports/model_evaluation.*`:

```bash
cd backend
pip install -r requirements.txt
pip install -r requirements-dev.txt
cd ..
python backend/ml/train_model.py
python backend/ml/evaluate_models.py
pytest backend/tests -v
```

On Render (`render.yaml`), `buildCommand` runs `pip install -r backend/requirements.txt && python backend/ml/train_model.py && python backend/ml/evaluate_models.py` so `model_status.json` exists before startup.

---

#### Evaluation and Limitations

All preprocessing (`ColumnTransformer` median/mode `SimpleImputer`, `OrdinalEncoder`, `OneHotEncoder`) is fitted strictly on the 70% training split (`n=4,914`) and inside each CV fold before evaluating on validation (`n=1,054`) and test (`n=1,054`) splits (`students_mental_health_survey.csv`, 7,022 rows; target mean `0.4653`, std `0.1838`).

| Model | Train MAE | Train R² | 5-Fold CV MAE (± std) | Test MAE | Test RMSE | Test R² | Test MAE Diff vs Mean [95% Boot CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dummy (mean)` | 0.1482 | 0.0000 | 0.1483 (±0.0038) | 0.1483 | 0.1825 | -0.0001 | +0.0000 [+0.0000, +0.0000] |
| `Dummy (median)` | 0.1480 | -0.0008 | 0.1480 (±0.0037) | 0.1483 | 0.1825 | -0.0004 | +0.0001 [-0.0002, +0.0004] |
| `LinearRegression` | 0.1444 | 0.0458 | 0.1452 (±0.0044) | 0.1477 | 0.1798 | +0.0291 | +0.0006 [-0.0015, +0.0031] |
| `RidgeCV` | 0.1445 | 0.0457 | 0.1452 (±0.0044) | 0.1476 | 0.1798 | +0.0292 | +0.0007 [-0.0013, +0.0030] |
| `LassoCV` | 0.1445 | 0.0452 | 0.1450 (±0.0045) | 0.1477 | 0.1798 | +0.0292 | +0.0007 [-0.0013, +0.0029] |
| `RandomForest (current)` | 0.0959 | 0.5757 | 0.1473 (±0.0031) | 0.1490 | 0.1825 | -0.0006 | -0.0007 [-0.0036, +0.0023] |
| `RandomForest (regularized)` | 0.1401 | 0.1013 | 0.1453 (±0.0042) | 0.1479 | 0.1803 | +0.0233 | +0.0004 [-0.0018, +0.0028] |
| `HistGradientBoosting` | 0.1364 | 0.1501 | 0.1466 (±0.0034) | 0.1483 | 0.1815 | +0.0099 | +0.0000 [-0.0024, +0.0027] |

- **Verdict:** **no model beats the baseline; the data shows no usable signal for these features.** Every bootstrap 95% CI on test MAE difference crosses zero, and numeric feature correlations on the training split are near zero (`Age r=+0.0065`, `CGPA r=-0.0051`, `Semester_Credit_Load r=+0.0229`, `Financial_Stress r=-0.0112`).

#### How the Scoring Source Is Chosen
`backend/ml/model_status.json` enforces an explicit gating rule: the trained model is marked `"usable": true` **only** if its 5-fold CV MAE improves over `Dummy (mean)` by at least **5%** AND its test $R^2 > 0.05$.
- Because the current dataset does not pass this bar (`usable: false`), `backend/services/ml_service.py` automatically routes `/api/predict` and `/api/checkin` to `compute_heuristic_score()` (`"source": "heuristic"`), and `/api/feature-importance` returns the heuristic's scoring weights with `"kind": "scoring_weights"`.
- If a future dataset/model passes the gating rule (`usable: true`), `ml_service.py` routes to `"source": "random_forest"` and `"kind": "model_importance"`.

#### What Each Check-In Input Does
When `source` is `"heuristic"`, the 0–1 score is computed from `HEURISTIC_WEIGHTS` in `backend/services/ml_service.py` (author-chosen weights, **not clinically validated**):
- `course_stress` (0–10, weight `0.28`): academic workload/deadline strain
- `binge_episodes` (0–10, weight `0.22`): loss-of-control eating episodes
- `meme_mood` (`calm`/`soft`/`spiky`/`overwhelmed`, weight `0.15`): self-reported emotional tone
- `relationship_status` (`single`/`in_relationship`/`complicated`/`prefer_not`, weight `0.12`): interpersonal support/strain context
- `substance_use` (`never`/`rarely`/`sometimes`/`often`, weight `0.10`): substance coping frequency
- `sleep_quality` (1–5, weight `0.08`): recent sleep quality
- `social_support` (1–5, weight `0.05`): perceived support network
- **Optional history-only fields (`physical_activity`, `diet_quality`, `financial_stress`, `semester_credit_load`, `cgpa` [0–4 scale], `age`):** clearly labeled as optional in `CheckInPage.tsx`, persisted to SQLite (`serenity_checkins`), and **do not affect the heuristic score yet** (kept available for future modeling if a validated dataset is added).

#### Support Resources & Helpline Configuration
All helpline numbers and the optional college counseling contact live in one frontend config file: `serenity-frontend/src/config/supportResources.ts`. `COLLEGE_COUNSELING_CONTACT` defaults to `''` (empty) and any empty or `TODO`-prefixed value is automatically hidden so no placeholder text renders. **Helpline numbers should be re-verified periodically.**

#### Post-Deploy Checklist
After deploying backend (Render) and frontend (Vercel):
1. **Verify backend health & scoring source:**
   - `GET https://<your-backend-host>/api/health` → `{"status": "ok", "service": "serenity-backend"}`.
   - `POST https://<your-backend-host>/api/predict` → confirm `"source"` matches `backend/ml/model_status.json` (`"heuristic"` when `usable: false`, `"random_forest"` only if `usable: true`) and `"final_score"` is in `[0, 1]`.
   - `GET https://<your-backend-host>/api/feature-importance` → confirm `"kind"` is `"scoring_weights"` (7 items summing to `1.00`) when gated off, or `"model_importance"` when usable.
2. **Verify live frontend UI:**
   - Open the deployed site, complete a check-in, and confirm the Story and Dashboard pages show `"Score from a transparent weighted check-in formula"` near the score (when `source` is `"heuristic"`).
   - Confirm the persistent disclaimer renders cleanly with Tele-MANAS (`14416` or `1-800-891-4416`), `112`, and the trusted-support line, with **no placeholder (`TODO`) string**.
   - Open `/therapist` and confirm the factor chart is labeled `"Scoring weights"` (matching `"kind": "scoring_weights"`).

#### Frontend Tests
```bash
cd serenity-frontend
npm run lint
npm run build
node --experimental-strip-types --test tests/supportResources.test.mjs
```


