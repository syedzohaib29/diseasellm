from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

# Ensure pickle can resolve classes that were saved from train_model/app.py.
from train_model import FeatureOrderTransformer, LabelEncodedClassifier  # noqa: F401
from train_model import train

from diseases_symptoms_mapping import DISEASE_SYMPTOMS

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_FILE = ROOT / "model_bundle.pkl"
CSV_FILE = ROOT / "symptoms_diseases.csv"

# Synonym mapping to normalize user words to vocab items.
SYNONYMS: Dict[str, List[str]] = {
    "fever": ["fever", "temperature", "high temperature", "hot", "feverish"],
    "chills": ["chills", "feeling cold", "shivering", "rigors", "cold sweats"],
    "cough": ["cough", "coughing", "dry cough", "wet cough", "hacking"],
    "sore_throat": [
        "sore throat", "throat pain", "throat hurts", "painful throat",
        "throat irritation", "scratchy throat",
    ],
    "fatigue": [
        "tired", "fatigue", "exhausted", "no energy", "weakness", "lethargic",
        "exhaustion", "tired all the time", "worn out",
    ],
    "headache": [
        "headache", "head pain", "head hurts", "head pounding", "migraine",
        "head throbbing",
    ],
    "nausea": [
        "nausea", "nauseous", "queasy", "sick to stomach", "feel sick",
        "want to throw up",
    ],
    "vomiting": [
        "vomit", "vomiting", "throw up", "throwing up", "getting sick",
        "being sick",
    ],
    "diarrhea": [
        "diarrhea", "loose stool", "runny stool", "watery stool",
        "frequent bowel movements", "loose motion",
    ],
    "runny_nose": ["runny nose", "drippy nose", "nasal discharge", "nose running"],
    "congestion": [
        "congestion", "stuffy nose", "blocked nose", "nasal congestion",
        "sinus congestion", "stuffed up",
    ],
    "body_ache": [
        "body ache", "body aches", "aching", "body pain", "general pain",
        "everything hurts",
    ],
    "muscle_pain": [
        "muscle pain", "muscular pain", "sore muscles", "muscle aches", "myalgia",
        "muscles hurt",
    ],
    "muscle_weakness": [
        "muscle weakness", "weak muscles", "loss of strength",
        "muscles feel weak", "decreased strength",
    ],
    "joint_pain": [
        "joint pain", "painful joints", "arthralgia", "joints hurt",
        "joint aches", "sore joints",
    ],
    "joint_swelling": [
        "joint swelling", "swollen joints", "puffy joints", "inflamed joints",
    ],
    "shortness_of_breath": [
        "shortness of breath", "breathless", "difficulty breathing",
        "hard to breathe", "dyspnea", "can't catch breath", "cant breathe",
    ],
    "wheezing": ["wheezing", "wheeze", "whistling breath", "noisy breathing"],
    "loss_of_smell": [
        "loss of smell", "can't smell", "no smell", "anosmia", "reduced smell",
        "lost smell",
    ],
    "loss_of_taste": [
        "loss of taste", "can't taste", "no taste", "food tasteless", "ageusia",
        "lost taste",
    ],
    "chest_pain": [
        "chest pain", "pain in chest", "chest tightness", "chest pressure",
        "chest discomfort",
    ],
    "facial_pain": [
        "facial pain", "face pain", "face ache", "pain in face", "sinus pain",
    ],
    "vision_problems": [
        "vision problems", "blurry vision", "trouble seeing", "visual disturbance",
        "sight issues",
    ],
    "eye_irritation": [
        "eye irritation", "itchy eyes", "watery eyes", "red eyes", "eye redness",
        "burning eyes",
    ],
    "dizziness": [
        "dizziness", "dizzy", "lightheaded", "vertigo", "unsteady", "room spinning",
    ],
    "confusion": [
        "confusion", "confused", "disoriented", "mental fog", "brain fog",
        "can't think clearly",
    ],
    "depression": [
        "depression", "feeling down", "depressed", "hopeless", "no interest",
        "sadness", "low mood",
    ],
    "anxiety": [
        "anxiety", "anxious", "worried", "nervous", "panic", "stress", "on edge",
    ],
    "sleep_problems": [
        "sleep problems", "can't sleep", "insomnia", "trouble sleeping",
        "poor sleep", "restless sleep",
    ],
    "increased_thirst": [
        "increased thirst", "very thirsty", "excessive thirst",
        "drinking lots of water", "polydipsia",
    ],
    "frequent_urination": [
        "frequent urination", "peeing a lot", "urinating often", "polyuria",
        "bathroom frequently",
    ],
    "abdominal_pain": [
        "abdominal pain", "stomach pain", "tummy pain", "belly pain",
        "stomach ache", "gut pain",
    ],
    "bloating": [
        "bloating", "bloated", "swollen abdomen", "distended stomach",
        "stomach swelling",
    ],
    "constipation": [
        "constipation", "can't poop", "hard stools", "difficulty passing stool",
        "irregular bowel movements",
    ],
    "loss_of_appetite": [
        "loss of appetite", "no appetite", "don't want to eat", "reduced appetite",
        "poor appetite", "not hungry",
    ],
    "weight_loss": [
        "weight loss", "losing weight", "dropped weight", "unexplained weight loss",
        "getting thinner",
    ],
    "weight_gain": [
        "weight gain", "gaining weight", "unexplained weight gain", "getting heavier",
    ],
    "night_sweats": [
        "night sweats", "sweating at night", "nocturnal sweating", "waking up sweating",
    ],
    "slow_healing": [
        "slow healing", "wounds heal slowly", "cuts take long to heal",
        "poor wound healing",
    ],
    "blurred_vision": [
        "blurred vision", "fuzzy vision", "can't see clearly",
    ],
    "muscle_tension": [
        "muscle tension", "tense muscles", "tight muscles", "muscle stiffness",
    ],
    "cold_intolerance": [
        "cold intolerance", "always cold", "sensitive to cold", "can't get warm",
    ],
    "sneezing": ["sneezing", "sneeze", "sneezes"],
    "rash": ["rash", "skin rash", "rashes", "red spots"],
}

TOKEN_TO_SYMPTOM: Dict[str, str] = {}
for _key, _syns in SYNONYMS.items():
    for _s in _syns:
        TOKEN_TO_SYMPTOM[_s.lower()] = _key


class ModelService:
    def __init__(self) -> None:
        self.model = None
        self.vocab: List[str] = []
        self.label_encoder = None

    def load(self) -> None:
        obj = None
        try:
            with open(BUNDLE_FILE, "rb") as f:
                obj = pickle.load(f)
        except Exception:
            obj = train(csv_path=str(CSV_FILE), bundle_file=str(BUNDLE_FILE))
            if obj is None:
                with open(BUNDLE_FILE, "rb") as f:
                    obj = pickle.load(f)

        pipeline = obj.pipeline if hasattr(obj, "pipeline") else obj
        self.model = pipeline

        try:
            self.vocab = list(pipeline.named_steps["order"].feature_names_)
        except Exception:
            self.vocab = []

        try:
            self.label_encoder = pipeline.named_steps["clf"].le_
        except Exception:
            self.label_encoder = None

    @property
    def ready(self) -> bool:
        return self.model is not None and bool(self.vocab) and self.label_encoder is not None

    def extract_symptoms(self, text: str) -> Set[str]:
        text = (text or "").lower()
        found: Set[str] = set()
        sorted_syns = sorted(TOKEN_TO_SYMPTOM.keys(), key=lambda x: -len(x))
        for syn in sorted_syns:
            if syn in text:
                found.add(TOKEN_TO_SYMPTOM[syn])
                text = text.replace(syn, " ")
        words = re.findall(r"[a-zA-Z_']+", text)
        for w in words:
            key = TOKEN_TO_SYMPTOM.get(w)
            if key:
                found.add(key)
        return found

    def vectorize(self, symptoms: Set[str]) -> np.ndarray:
        return np.array([[1 if s in symptoms else 0 for s in self.vocab]], dtype=int)

    def predict(self, text: str, selected_symptoms: List[str], top_k: int = 5) -> Tuple[Set[str], np.ndarray, np.ndarray]:
        found = self.extract_symptoms(text)
        for s in selected_symptoms or []:
            if s in self.vocab:
                found.add(s)
        x = self.vectorize(found)
        probs = self.model.predict_proba(x)[0]
        top_idx = np.argsort(probs)[::-1][:top_k]
        return found, probs, top_idx

    def get_disease_profile(self, disease: str) -> Dict[str, List[str]]:
        # handle small naming differences
        key = disease
        if key not in DISEASE_SYMPTOMS and disease == "Influenza (Flu)":
            key = "Influenza"
        profile = DISEASE_SYMPTOMS.get(key, {"common": [], "occasional": [], "rare": []})
        return profile


service = ModelService()
