# Disease Detector

An AI-assisted symptom checker demo that suggests possible conditions from user-reported symptoms. It includes a **Next.js frontend**, a **FastAPI backend**, an improved synthetic training dataset, and a stronger assistant-style response engine (triage, matched symptoms, follow-up questions).

> **Medical disclaimer:** This project is for educational/demo purposes only. It is not medical advice, diagnosis, or treatment.

## What's new (v2)

- **Next.js frontend** (`frontend/`) — modern chat-like symptom checker UI with symptom chips, confidence bars, triage banner, and follow-up questions.
- **FastAPI backend** (`backend/`) — clean API for symptom prediction (`/api/predict`, `/api/symptoms`, `/health`).
- **Improved synthetic data** — larger (200 samples/disease), reproducible generator with symptom-cluster co-occurrence and lower noise (`diseases_symptoms_mapping.py`).
- **Improved assistant responses** — structured triage (self-care / clinician / urgent), condition-specific guidance, matched-symptom explanation, and follow-up questions.
- **Self-healing model load** — if a pickled model is incompatible with the installed scikit-learn version, the backend/app retrains from the bundled CSV automatically.

## Project structure

```text
.
├── backend/                      # FastAPI backend
│   ├── main.py                   # API routes (/api/predict, /api/symptoms, /health)
│   ├── model_service.py          # Model loading, NLP symptom extraction, inference
│   ├── response_engine.py        # Triage + assistant response generation
│   └── schemas.py                # Pydantic request/response models
├── frontend/                     # Next.js (App Router) frontend
│   └── src/
│       ├── app/page.tsx          # Symptom checker UI
│       └── lib/api.ts            # Backend API client
├── diseases_symptoms_mapping.py  # Improved synthetic dataset generator
├── train_model.py                # Model training pipeline
├── symptoms_diseases.csv         # Generated training dataset
├── model_bundle.pkl              # Trained model bundle (auto-rebuilt if incompatible)
├── app.py                        # Legacy Streamlit demo (still works)
└── requirements.txt
```

## Quick start

### 1) Backend (FastAPI)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# run from repo root
uvicorn backend.main:app --reload --port 8000
```

API will be available at `http://localhost:8000` (`/health`, `/api/symptoms`, `/api/predict`).

### 2) Frontend (Next.js)

```bash
cd frontend
npm install
cp .env.example .env.local   # optional; defaults to http://localhost:8000
npm run dev
```

Open `http://localhost:3000`.

## API example

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"fever, cough, sore throat and fatigue for 2 days","selected_symptoms":[],"top_k":5}'
```

## Regenerate the dataset / retrain

```bash
python diseases_symptoms_mapping.py   # regenerates symptoms_diseases.csv
python train_model.py                 # retrains and saves model_bundle.pkl
```

## Legacy Streamlit app

The original Streamlit demo is still available:

```bash
streamlit run app.py
```

## Model

- **Model:** RandomForestClassifier (scikit-learn) inside a Pipeline
- **Features:** binary symptom vector (44 symptoms)
- **Labels:** 20 conditions
- **Dataset:** synthetic, generated from curated disease→symptom profiles (with realistic co-occurrence/noise)

## Notes

- The app detects red-flag symptoms (e.g. chest pain, shortness of breath, confusion) and surfaces urgent-care guidance.
- Predictions are probabilistic suggestions based on symptom overlap — not a clinical diagnosis.
