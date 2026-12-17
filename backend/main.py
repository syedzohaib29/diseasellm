from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .model_service import service
from .response_engine import build_assistant_response
from .schemas import PredictRequest, PredictResponse, SymptomsResponse

app = FastAPI(
    title="Disease Detector API",
    version="2.0.0",
    description="Symptom-based disease prediction API (demo). Not medical advice.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    service.load()


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": service.ready, "symptoms": len(service.vocab)}


@app.get("/api/symptoms", response_model=SymptomsResponse)
def get_symptoms():
    if not service.ready:
        raise HTTPException(status_code=503, detail="Model not ready")

    # Group symptoms for nicer UI
    groups = {
        "General": ["fever", "chills", "fatigue", "night_sweats", "weight_loss", "weight_gain"],
        "Respiratory": [
            "cough", "sore_throat", "runny_nose", "congestion", "sneezing",
            "shortness_of_breath", "wheezing", "loss_of_smell", "loss_of_taste",
        ],
        "Pain / Neuro": [
            "headache", "body_ache", "muscle_pain", "muscle_weakness", "muscle_tension",
            "joint_pain", "joint_swelling", "chest_pain", "facial_pain", "dizziness",
            "confusion", "vision_problems", "blurred_vision",
        ],
        "Digestive": [
            "nausea", "vomiting", "diarrhea", "abdominal_pain", "bloating",
            "constipation", "loss_of_appetite",
        ],
        "Mental / Sleep": ["anxiety", "depression", "sleep_problems"],
        "Other": [
            "eye_irritation", "increased_thirst", "frequent_urination",
            "slow_healing", "cold_intolerance", "rash",
        ],
    }
    # Keep only symptoms known to the model, preserve order
    filtered = {k: [s for s in v if s in service.vocab] for k, v in groups.items()}
    # Include any uncategorized symptoms
    seen = {s for vals in filtered.values() for s in vals}
    rest = [s for s in service.vocab if s not in seen]
    if rest:
        filtered["Other"] = filtered.get("Other", []) + rest

    return SymptomsResponse(symptoms=service.vocab, groups=filtered)


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not service.ready:
        raise HTTPException(status_code=503, detail="Model not ready")

    found, probs, top_idx = service.predict(
        text=req.text,
        selected_symptoms=req.selected_symptoms,
        top_k=req.top_k,
    )

    if not found:
        # Return a helpful response instead of hard error
        from .schemas import AssistantResponse, Triage

        assistant = AssistantResponse(
            summary=(
                "I couldn't detect recognizable symptoms from your input. "
                "Describe what you're feeling (e.g. 'fever, sore throat, fatigue') or select symptoms from the list."
            ),
            triage=Triage(
                level="self_care",
                label="More info needed",
                message="Add a few symptoms so I can suggest possible conditions.",
            ),
            detected_symptoms=[],
            predictions=[],
            follow_up_questions=[
                "What symptoms are you experiencing right now?",
                "When did they start, and how severe are they?",
                "Do you have fever, pain, breathing issues, or stomach symptoms?",
            ],
            disclaimer=(
                "This tool is for informational/demo purposes only and is not medical advice, diagnosis, or treatment."
            ),
        )
        return PredictResponse(ok=True, assistant=assistant)

    assistant = build_assistant_response(
        user_text=req.text,
        found=found,
        probs=probs,
        top_idx=top_idx,
        label_encoder=service.label_encoder,
        get_profile=service.get_disease_profile,
    )
    return PredictResponse(ok=True, assistant=assistant)


# Serve the built Next.js frontend (all-in-one deployment).
# Build frontend first: `cd frontend && npm install && npm run build`
FRONTEND_OUT = Path(__file__).resolve().parents[1] / "frontend" / "out"
if FRONTEND_OUT.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_OUT), html=True), name="frontend")
