from typing import List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(default="", description="Free-text symptom description")
    selected_symptoms: List[str] = Field(
        default_factory=list,
        description="Explicit symptom keys selected by the user",
    )
    top_k: int = Field(default=5, ge=1, le=10)


class Prediction(BaseModel):
    disease: str
    probability: float
    confidence_pct: int
    matched_symptoms: List[str]
    typical_symptoms: List[str]
    advice: str


class Triage(BaseModel):
    level: str
    label: str
    message: str


class AssistantResponse(BaseModel):
    summary: str
    triage: Triage
    detected_symptoms: List[str]
    predictions: List[Prediction]
    follow_up_questions: List[str]
    disclaimer: str


class PredictResponse(BaseModel):
    ok: bool = True
    assistant: AssistantResponse


class SymptomsResponse(BaseModel):
    symptoms: List[str]
    groups: dict
