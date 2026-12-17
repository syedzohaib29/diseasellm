from __future__ import annotations

from typing import Dict, List, Set

import numpy as np

from .schemas import AssistantResponse, Prediction, Triage

RED_FLAG_SYMPTOMS = {
    "chest_pain",
    "shortness_of_breath",
    "confusion",
    "severe_bleeding",
}

URGENT_COMBOS = [
    {"chest_pain", "shortness_of_breath"},
    {"confusion", "fever"},
    {"shortness_of_breath", "wheezing"},
]

DISEASE_GUIDANCE: Dict[str, Dict[str, str]] = {
    "Common Cold": {
        "advice": "Usually mild and self-limiting. Rest, fluids, and symptom relief (saline, warm drinks) are often enough.",
        "care": "See a clinician if symptoms last >10 days, worsen after improving, or you develop high fever or breathing trouble.",
    },
    "Influenza": {
        "advice": "Flu can cause sudden fever, aches, and fatigue. Rest, hydrate, and use fever/pain relief as appropriate.",
        "care": "Seek care early if you're high-risk, pregnant, elderly, immunocompromised, or have breathing difficulty/chest pain.",
    },
    "Influenza (Flu)": {
        "advice": "Flu can cause sudden fever, aches, and fatigue. Rest, hydrate, and use fever/pain relief as appropriate.",
        "care": "Seek care early if you're high-risk, pregnant, elderly, immunocompromised, or have breathing difficulty/chest pain.",
    },
    "COVID-19": {
        "advice": "Possible COVID-19. Consider testing, avoid exposing others, and monitor symptoms closely.",
        "care": "Get urgent care for trouble breathing, persistent chest pain/pressure, confusion, or bluish lips/face.",
    },
    "Pneumonia": {
        "advice": "Pneumonia can be serious, especially with fever, cough, chest pain, or breathlessness.",
        "care": "Prompt medical evaluation is recommended (a clinician may check oxygen levels and order chest imaging).",
    },
    "Tuberculosis": {
        "advice": "Symptoms like prolonged cough, fever, night sweats, and weight loss need medical evaluation.",
        "care": "See a clinician promptly for TB testing. Avoid close contact until evaluated if TB is suspected.",
    },
    "Bronchial Asthma": {
        "advice": "Wheezing or chest tightness may indicate asthma or an asthma flare.",
        "care": "Use your prescribed reliever plan if you have one. Seek urgent care if you struggle to speak, relief doesn't work, or symptoms rapidly worsen.",
    },
    "Hypertension": {
        "advice": "Headache/dizziness/chest symptoms can be associated with high blood pressure, but are not specific.",
        "care": "Check blood pressure if possible. Seek urgent care for severe headache, chest pain, confusion, weakness, or vision changes.",
    },
    "Migraine": {
        "advice": "Migraine often causes headache with nausea or sensitivity symptoms. Rest in a dark, quiet room and hydrate.",
        "care": "Seek urgent care for sudden 'worst headache', new neurological symptoms, fainting, or headache after injury.",
    },
    "GERD": {
        "advice": "Symptoms may fit acid reflux. Smaller meals, avoiding trigger foods, and not lying down soon after eating can help.",
        "care": "Seek care urgently for chest pain with sweating/shortness of breath, or if you have trouble swallowing or vomiting blood.",
    },
    "Peptic Ulcer": {
        "advice": "Upper abdominal pain with nausea/bloating can occur with ulcers. Avoid NSAIDs and alcohol until assessed.",
        "care": "Seek urgent care for black/tarry stools, vomiting blood, severe persistent pain, or fainting.",
    },
    "Type 2 Diabetes": {
        "advice": "Increased thirst, frequent urination, fatigue, and blurred vision can be related to high blood sugar.",
        "care": "Arrange a clinician visit for blood glucose/HbA1c testing. Seek urgent care for confusion, vomiting, or severe weakness.",
    },
    "Hypothyroidism": {
        "advice": "Fatigue, weight gain, and cold intolerance can be consistent with low thyroid function.",
        "care": "A clinician can confirm with thyroid blood tests (TSH/T4) and advise treatment if needed.",
    },
    "Major Depression": {
        "advice": "Persistent low mood, low energy, and loss of interest deserve support. You don't have to handle this alone.",
        "care": "Consider reaching out to a mental health professional. If you feel at risk of harming yourself, seek emergency help immediately.",
    },
    "Generalized Anxiety": {
        "advice": "Anxiety can cause physical symptoms (tension, poor sleep, fatigue). Breathing exercises and routine can help in the short term.",
        "care": "Consider professional support if symptoms persist or affect daily life. Seek urgent help for panic with chest pain or breathing trouble.",
    },
    "Rheumatoid Arthritis": {
        "advice": "Joint pain/swelling with fatigue can suggest inflammatory arthritis.",
        "care": "A clinician/rheumatologist evaluation is recommended, especially if swelling/stiffness lasts >6 weeks.",
    },
    "Chronic Sinusitis": {
        "advice": "Congestion, facial pain, and reduced smell can occur with chronic sinus inflammation.",
        "care": "See a clinician if symptoms last >10-12 days, recur often, or you develop high fever or severe facial swelling.",
    },
    "Seasonal Allergies": {
        "advice": "Sneezing, itchy/watery eyes, and runny nose often fit allergies. Allergen avoidance and antihistamines may help.",
        "care": "See a clinician if symptoms are persistent, affect sleep/work, or you have wheezing/shortness of breath.",
    },
    "Celiac Disease": {
        "advice": "Digestive symptoms with bloating/diarrhea/fatigue can have many causes, including celiac disease.",
        "care": "See a clinician for appropriate testing (do not start a gluten-free diet before testing unless advised).",
    },
    "Irritable Bowel Syndrome": {
        "advice": "IBS can cause abdominal pain with bowel changes. Diet triggers, stress, and sleep can influence symptoms.",
        "care": "Seek care for red flags: blood in stool, unexplained weight loss, fever, anemia, or persistent nighttime symptoms.",
    },
    "Multiple Sclerosis": {
        "advice": "Neurological symptoms like vision problems, weakness, and dizziness need careful evaluation.",
        "care": "Please see a clinician/neurologist for proper assessment. Seek urgent care for sudden severe weakness, confusion, or vision loss.",
    },
}


def _pretty(symptom: str) -> str:
    return symptom.replace("_", " ").strip()


def _triage(found: Set[str], probs: np.ndarray, top_idx: np.ndarray, labels: List[str]) -> Triage:
    top_prob = float(probs[top_idx[0]]) if len(top_idx) else 0.0
    red_flags = sorted(found.intersection(RED_FLAG_SYMPTOMS))

    combo_hit = any(combo.issubset(found) for combo in URGENT_COMBOS)
    if red_flags or combo_hit:
        return Triage(
            level="urgent",
            label="Seek urgent care",
            message=(
                "Some symptoms you reported can be serious ("
                + ", ".join(_pretty(s) for s in (red_flags or ["concerning combination"]))
                + "). If symptoms are severe or worsening, seek urgent medical care now."
            ),
        )

    # Moderate confidence but non-urgent presentation
    if top_prob >= 0.45:
        return Triage(
            level="doctor",
            label="Consider a clinician visit",
            message=(
                "Your symptom pattern has a plausible match, but this is not a diagnosis. "
                "Consider booking a clinician visit, especially if symptoms persist or worsen."
            ),
        )

    return Triage(
        level="self_care",
        label="Monitor and self-care",
        message=(
            "No urgent red-flag pattern was detected from the symptoms provided. "
            "Monitor your symptoms, rest, hydrate, and seek care if they worsen or new symptoms appear."
        ),
    )


def _follow_up_questions(found: Set[str], top_labels: List[str]) -> List[str]:
    questions: List[str] = []
    if "fever" in found:
        questions.append("How high is your temperature, and how long have you had the fever?")
    if "cough" in found or "shortness_of_breath" in found:
        questions.append("Is the cough/breathing issue getting worse, and do you have chest pain?")
    if "abdominal_pain" in found or "diarrhea" in found or "vomiting" in found:
        questions.append("Are you able to keep fluids down, and have you noticed blood in stool/vomit?")
    if "headache" in found:
        questions.append("Did the headache start suddenly, and is it the worst headache you've had?")
    if not questions:
        questions.append("When did these symptoms start, and how severe are they (mild/moderate/severe)?")

    # Add a condition-specific question
    top = top_labels[0] if top_labels else ""
    if top in {"Type 2 Diabetes"} and "frequent_urination" in found:
        questions.append("Have you been able to check your blood sugar recently?")
    elif top in {"Major Depression", "Generalized Anxiety"}:
        questions.append("Have these feelings been affecting your daily life or sleep for more than 2 weeks?")
    elif len(questions) < 3:
        questions.append("Do you have any chronic conditions, medications, or allergies?")

    # Deduplicate while preserving order
    seen = set()
    out = []
    for q in questions:
        if q not in seen:
            out.append(q)
            seen.add(q)
    return out[:3]


def build_assistant_response(
    *,
    user_text: str,
    found: Set[str],
    probs: np.ndarray,
    top_idx: np.ndarray,
    label_encoder,
    get_profile,
) -> AssistantResponse:
    labels = [label_encoder.inverse_transform([int(i)])[0] for i in top_idx]
    triage = _triage(found, probs, top_idx, labels)

    predictions: List[Prediction] = []
    for idx in top_idx:
        label = label_encoder.inverse_transform([int(idx)])[0]
        prob = float(probs[idx])
        profile = get_profile(label)
        typical = list(dict.fromkeys(profile.get("common", []) + profile.get("occasional", []) + profile.get("rare", [])))
        matched = sorted(set(typical).intersection(found))
        guidance = DISEASE_GUIDANCE.get(label, {})
        advice = guidance.get(
            "advice",
            "This is a possible match based on symptom overlap. Monitor symptoms and rest/hydrate as appropriate.",
        )
        care = guidance.get("care", "See a clinician if symptoms are severe, persistent, or worsening.")
        predictions.append(
            Prediction(
                disease=label,
                probability=round(prob, 4),
                confidence_pct=int(round(prob * 100)),
                matched_symptoms=matched,
                typical_symptoms=typical[:8],
                advice=f"{advice} {care}",
            )
        )

    if not found:
        summary = (
            "I couldn't confidently detect symptoms from your message. "
            "Try describing what you're feeling in plain language (for example: 'fever, cough, and sore throat for 2 days')."
        )
    else:
        top = predictions[0]
        pretty = ", ".join(_pretty(s) for s in sorted(found))
        summary = (
            f"Based on the symptoms you reported ({pretty}), the closest match is **{top.disease}** "
            f"(model confidence {top.confidence_pct}%). This is a decision-support suggestion, not a medical diagnosis."
        )

    follow_ups = _follow_up_questions(found, labels)

    disclaimer = (
        "This tool is for informational/demo purposes only and is not medical advice, diagnosis, or treatment. "
        "If you have severe symptoms or feel unsafe, seek emergency medical care."
    )

    return AssistantResponse(
        summary=summary,
        triage=triage,
        detected_symptoms=sorted(found),
        predictions=predictions,
        follow_up_questions=follow_ups,
        disclaimer=disclaimer,
    )
