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

### Machine Learning Model & Integration

> **Disclaimer:** Serenity is a student project created for wellness awareness and educational purposes. It is **not** a clinical or medical diagnostic tool and should not be used to make healthcare decisions.

#### Training & Regenerating the Model
The trained model artifact (`backend/ml/student_mh_model.pkl`, ~3.34 MB compressed) is excluded from git via `backend/.gitignore`. To train and regenerate it locally (from the repository root):

```bash
cd backend
pip install -r requirements.txt
cd ..
python backend/ml/train_model.py
```

On Render (`render.yaml`), `buildCommand` runs `pip install -r backend/requirements.txt && python backend/ml/train_model.py` automatically.

**Observed Evaluation Metrics** (`students_mental_health_survey.csv`, 7,022 rows; 4,914 train / 1,054 val / 1,054 test):
- **Train:** MAE `0.0958`, RMSE `0.1197`, R² `0.5759`
- **Validation:** MAE `0.1525`, RMSE `0.1869`, R² `-0.0127`
- **5-Fold Cross-Validation:** MAE `0.1473` (`+/- 0.0031`)
- **Test:** MAE `0.1490`, RMSE `0.1825`, R² `-0.0002`

#### Check-In to Model Feature Mapping
`backend/services/ml_service.py` maps the check-in payload to the 17 survey features expected by `MentalHealthPredictor`:

| Check-In Input | Model Feature | Mapping |
|---|---|---|
| `sleep_quality` (`1–5`) | `Sleep_Quality` | `1–2` → `Poor`, `3` → `Average`, `4–5` → `Good` |
| `social_support` (`1–5`) | `Social_Support` | `1–2` → `Low`, `3` → `Moderate`, `4–5` → `High` |
| `substance_use` | `Substance_Use` | `never` → `Never`, `rarely` / `sometimes` → `Occasionally`, `often` → `Frequently` |
| `relationship_status` | `Relationship_Status` | `single` → `Single`, `in_relationship` → `In a Relationship`, `married` → `Married`; `complicated` / `prefer_not` → training mode (`Single`) |
| `financial_stress` (`0–5`) | `Financial_Stress` | Clamped numeric `0–5` (training median `2.0` if omitted) |
| `physical_activity` | `Physical_Activity` | `low` / `moderate` / `high` → `Low` / `Moderate` / `High` |
| `diet_quality` | `Diet_Quality` | `poor` / `average` / `good` → `Poor` / `Average` / `Good` |
| `semester_credit_load` | `Semester_Credit_Load` | Clamped numeric `1–35` (training median `22.0` if omitted) |
| `cgpa` (`0.0–4.0`) | `CGPA` | Clamped float `0.0–4.0` (training median `3.5` if omitted) |
| `age` | `Age` | Clamped numeric `16–60` (training median `22.0` if omitted) |

- **Unmapped subjective inputs (`course_stress`, `binge_episodes`, `meme_mood`):** These are intentionally **not** forced onto unrelated survey columns (such as `Financial_Stress` or `Semester_Credit_Load`). They are still stored in `serenity_checkins` and used if the weighted heuristic fallback runs.
- **Uncollected survey columns** (`Gender`, `Course`, `Residence_Type`, `Counseling_Service_Use`, `Extracurricular_Involvement`, `Family_History`, `Chronic_Illness`) use training-set medians/modes saved inside the model artifact.
- **Fallback behavior:** If `backend/ml/student_mh_model.pkl` is missing or fails to load/predict, `ml_service.py` logs a warning and falls back to the weighted heuristic (`"source": "heuristic"` instead of `"random_forest"`).
- **Feature importance (`GET /api/feature-importance`):** Returns real `regressor.feature_importances_` aggregated by parent feature (summing one-hot columns for nominal features), sorted descending.

#### Known Limitations
1. **Weak dataset signal (near-zero test R²):** On `students_mental_health_survey.csv`, the input features have very weak linear/tree correlation with the composite target (`test_r2 = -0.0002`, `test_mae = 0.1490`), so the Random Forest overfits training splits (`train_r2 = 0.5759`) and predicts close to the dataset mean (~0.40–0.52) on unseen inputs.
2. **Survey vs. daily check-in mismatch:** The survey captures cross-sectional demographics/habits (`Course`, `Gender`, `Residence_Type`, `Family_History`, etc.) rather than acute daily mood (`meme_mood`, `binge_episodes`, `course_stress`).
3. **Impurity importance bias:** Random Forest impurity-based feature importance favors continuous/high-cardinality variables (`CGPA`, `Age`, `Semester_Credit_Load`) over low-cardinality categoricals.

#### Running Tests
```bash
python -m unittest discover -s backend/tests -v
```


