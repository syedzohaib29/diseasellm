import streamlit as st
import pickle
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from diseases_symptoms_mapping import DISEASE_SYMPTOMS

BUNDLE_FILE = "model_bundle.pkl"

st.set_page_config(
    page_title="Disease Detector — AI Symptom Triage",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


class FeatureOrderTransformer(BaseEstimator, TransformerMixin):
    """Transformer that records the feature (column) order from a DataFrame and
    converts incoming DataFrames to numpy arrays in that order.
    """

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = []
        return self

    def transform(self, X):
        if hasattr(X, "loc") and getattr(self, "feature_names_", None):
            return X[self.feature_names_].values
        return X


class LabelEncodedClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a classifier and a LabelEncoder so the estimator fits on raw labels
    and predicts decoded labels.
    """

    def __init__(self, base_clf=None):
        self.base_clf = base_clf

    def fit(self, X, y):
        self.le_ = LabelEncoder()
        y_enc = self.le_.fit_transform(y)
        self.base_clf.fit(X, y_enc)
        return self

    def predict(self, X):
        y_enc = self.base_clf.predict(X)
        return self.le_.inverse_transform(y_enc)

    def predict_proba(self, X):
        return self.base_clf.predict_proba(X)


def _train_fallback_bundle(bundle_file: str = BUNDLE_FILE):
    """Rebuild the model bundle when a saved pickle cannot be loaded."""
    from train_model import train

    pipeline = train(csv_path="symptoms_diseases.csv", bundle_file=bundle_file)
    return pipeline


@st.cache_data
def load_pipeline():
    """Load the pipeline bundle, retraining if the pickle is incompatible."""
    obj = None
    try:
        with open(BUNDLE_FILE, "rb") as f:
            obj = pickle.load(f)
    except Exception:
        obj = _train_fallback_bundle(BUNDLE_FILE)
        if obj is None:
            with open(BUNDLE_FILE, "rb") as f:
                obj = pickle.load(f)

    if hasattr(obj, "pipeline"):
        pipeline = obj.pipeline
    else:
        pipeline = obj

    try:
        vocab = pipeline.named_steps["order"].feature_names_
    except Exception:
        vocab = None

    try:
        le = pipeline.named_steps["clf"].le_
    except Exception:
        le = None

    return pipeline, vocab, le


model, SYMPTOMS, label_encoder = load_pipeline()

# synonym mapping to normalize user words to vocab items
SYNONYMS = {
    "fever": ["fever", "temperature", "high temperature", "hot", "feverish"],
    "chills": ["chills", "feeling cold", "shivering", "rigors", "cold sweats"],
    "cough": ["cough", "coughing", "dry cough", "wet cough", "hacking"],
    "sore_throat": ["sore throat", "throat pain", "throat hurts", "painful throat", "throat irritation", "scratchy throat"],
    "fatigue": ["tired", "fatigue", "exhausted", "no energy", "weakness", "lethargic", "exhaustion", "tired all the time", "worn out"],
    "headache": ["headache", "head pain", "head hurts", "head pounding", "migraine", "head throbbing"],
    "nausea": ["nausea", "nauseous", "queasy", "sick to stomach", "feel sick", "want to throw up"],
    "vomiting": ["vomit", "vomiting", "throw up", "throwing up", "getting sick", "being sick"],
    "diarrhea": ["diarrhea", "loose stool", "runny stool", "watery stool", "frequent bowel movements", "loose motion"],
    "runny_nose": ["runny nose", "drippy nose", "nasal discharge", "nose running"],
    "congestion": ["congestion", "stuffy nose", "blocked nose", "nasal congestion", "sinus congestion", "stuffed up"],
    "body_ache": ["body ache", "body aches", "aching", "body pain", "general pain", "everything hurts"],
    "muscle_pain": ["muscle pain", "muscular pain", "sore muscles", "muscle aches", "myalgia", "muscles hurt"],
    "muscle_weakness": ["muscle weakness", "weak muscles", "loss of strength", "muscles feel weak", "decreased strength"],
    "joint_pain": ["joint pain", "painful joints", "arthralgia", "joints hurt", "joint aches", "sore joints"],
    "joint_swelling": ["joint swelling", "swollen joints", "puffy joints", "inflamed joints"],
    "shortness_of_breath": ["shortness of breath", "breathless", "difficulty breathing", "hard to breathe", "dyspnea", "can't catch breath", "cant breathe"],
    "wheezing": ["wheezing", "wheeze", "whistling breath", "noisy breathing"],
    "loss_of_smell": ["loss of smell", "can't smell", "no smell", "anosmia", "reduced smell", "lost smell"],
    "loss_of_taste": ["loss of taste", "can't taste", "no taste", "food tasteless", "ageusia", "lost taste"],
    "chest_pain": ["chest pain", "pain in chest", "chest tightness", "chest pressure", "chest discomfort"],
    "facial_pain": ["facial pain", "face pain", "face ache", "pain in face", "sinus pain"],
    "vision_problems": ["vision problems", "blurry vision", "trouble seeing", "visual disturbance", "sight issues"],
    "eye_irritation": ["eye irritation", "itchy eyes", "watery eyes", "red eyes", "eye redness", "burning eyes"],
    "dizziness": ["dizziness", "dizzy", "lightheaded", "vertigo", "unsteady", "room spinning"],
    "confusion": ["confusion", "confused", "disoriented", "mental fog", "brain fog", "can't think clearly"],
    "depression": ["depression", "feeling down", "depressed", "hopeless", "no interest", "sadness", "low mood"],
    "anxiety": ["anxiety", "anxious", "worried", "nervous", "panic", "stress", "on edge"],
    "sleep_problems": ["sleep problems", "can't sleep", "insomnia", "trouble sleeping", "poor sleep", "restless sleep"],
    "increased_thirst": ["increased thirst", "very thirsty", "excessive thirst", "drinking lots of water", "polydipsia"],
    "frequent_urination": ["frequent urination", "peeing a lot", "urinating often", "polyuria", "bathroom frequently"],
    "abdominal_pain": ["abdominal pain", "stomach pain", "tummy pain", "belly pain", "stomach ache", "gut pain"],
    "bloating": ["bloating", "bloated", "swollen abdomen", "distended stomach", "stomach swelling"],
    "constipation": ["constipation", "can't poop", "hard stools", "difficulty passing stool", "irregular bowel movements"],
    "loss_of_appetite": ["loss of appetite", "no appetite", "don't want to eat", "reduced appetite", "poor appetite", "not hungry"],
    "weight_loss": ["weight loss", "losing weight", "dropped weight", "unexplained weight loss", "getting thinner"],
    "weight_gain": ["weight gain", "gaining weight", "unexplained weight gain", "getting heavier"],
    "night_sweats": ["night sweats", "sweating at night", "nocturnal sweating", "waking up sweating"],
    "slow_healing": ["slow healing", "wounds heal slowly", "cuts take long to heal", "poor wound healing"],
    "blurred_vision": ["blurred vision", "fuzzy vision", "can't see clearly"],
    "muscle_tension": ["muscle tension", "tense muscles", "tight muscles", "muscle stiffness"],
    "cold_intolerance": ["cold intolerance", "always cold", "sensitive to cold", "can't get warm"],
    "sneezing": ["sneezing", "sneeze", "sneezes"],
    "rash": ["rash", "skin rash", "rashes", "red spots"],
}

TOKEN_TO_SYMPTOM = {}
for key, synonyms in SYNONYMS.items():
    for s in synonyms:
        TOKEN_TO_SYMPTOM[s.lower()] = key


def extract_symptoms(text):
    text = (text or "").lower()
    found = set()
    for syn in sorted(TOKEN_TO_SYMPTOM.keys(), key=lambda x: -len(x)):
        if syn in text:
            found.add(TOKEN_TO_SYMPTOM[syn])
            text = text.replace(syn, " ")
    for w in re.findall(r"[a-zA-Z_']+", text):
        key = TOKEN_TO_SYMPTOM.get(w)
        if key:
            found.add(key)
    return found


def symptoms_to_vector(found_symptoms, vocab):
    return np.array([[1 if s in found_symptoms else 0 for s in vocab]], dtype=int)


RED_FLAGS = {"chest_pain", "shortness_of_breath", "confusion"}
URGENT_COMBOS = [{"chest_pain", "shortness_of_breath"}, {"confusion", "fever"}, {"shortness_of_breath", "wheezing"}]

DISEASE_GUIDANCE = {
    "Common Cold": ("Usually mild and self-limiting. Rest, fluids, and symptom relief are often enough.", "See a clinician if symptoms last >10 days, worsen after improving, or you develop high fever or breathing trouble."),
    "Influenza": ("Flu can cause sudden fever, aches, and fatigue. Rest, hydrate, and use fever/pain relief as appropriate.", "Seek care early if you're high-risk, pregnant, elderly, immunocompromised, or have breathing difficulty/chest pain."),
    "COVID-19": ("Possible COVID-19. Consider testing, avoid exposing others, and monitor symptoms closely.", "Get urgent care for trouble breathing, persistent chest pain/pressure, confusion, or bluish lips/face."),
    "Pneumonia": ("Pneumonia can be serious, especially with fever, cough, chest pain, or breathlessness.", "Prompt medical evaluation is recommended (a clinician may check oxygen levels and order chest imaging)."),
    "Tuberculosis": ("Prolonged cough, fever, night sweats, and weight loss need medical evaluation.", "See a clinician promptly for TB testing and avoid close contact until evaluated."),
    "Bronchial Asthma": ("Wheezing or chest tightness may indicate asthma or an asthma flare.", "Use your prescribed reliever plan if you have one. Seek urgent care if you struggle to speak or relief doesn't work."),
    "Hypertension": ("These symptoms can be associated with high blood pressure, but are not specific.", "Check blood pressure if possible. Seek urgent care for severe headache, chest pain, confusion, weakness, or vision changes."),
    "Migraine": ("Migraine often causes headache with nausea or sensitivity symptoms. Rest in a dark, quiet room and hydrate.", "Seek urgent care for sudden 'worst headache', new neurological symptoms, fainting, or headache after injury."),
    "GERD": ("Symptoms may fit acid reflux. Smaller meals and avoiding trigger foods can help.", "Seek care urgently for chest pain with sweating/shortness of breath, trouble swallowing, or vomiting blood."),
    "Peptic Ulcer": ("Upper abdominal pain with nausea/bloating can occur with ulcers. Avoid NSAIDs and alcohol until assessed.", "Seek urgent care for black/tarry stools, vomiting blood, severe persistent pain, or fainting."),
    "Type 2 Diabetes": ("Increased thirst, frequent urination, fatigue, and blurred vision can be related to high blood sugar.", "Arrange a clinician visit for blood glucose/HbA1c testing. Seek urgent care for confusion, vomiting, or severe weakness."),
    "Hypothyroidism": ("Fatigue, weight gain, and cold intolerance can be consistent with low thyroid function.", "A clinician can confirm with thyroid blood tests (TSH/T4) and advise treatment if needed."),
    "Major Depression": ("Persistent low mood, low energy, and loss of interest deserve support. You don't have to handle this alone.", "Consider reaching out to a mental health professional. If you feel at risk of harming yourself, seek emergency help immediately."),
    "Generalized Anxiety": ("Anxiety can cause physical symptoms (tension, poor sleep, fatigue). Breathing exercises and routine can help.", "Consider professional support if symptoms persist or affect daily life. Seek urgent help for panic with chest pain or breathing trouble."),
    "Rheumatoid Arthritis": ("Joint pain/swelling with fatigue can suggest inflammatory arthritis.", "A clinician/rheumatologist evaluation is recommended, especially if swelling/stiffness lasts >6 weeks."),
    "Chronic Sinusitis": ("Congestion, facial pain, and reduced smell can occur with chronic sinus inflammation.", "See a clinician if symptoms last >10-12 days, recur often, or you develop high fever or severe facial swelling."),
    "Seasonal Allergies": ("Sneezing, itchy/watery eyes, and runny nose often fit allergies. Avoid triggers and consider antihistamines.", "See a clinician if symptoms are persistent, affect sleep/work, or you have wheezing/shortness of breath."),
    "Celiac Disease": ("Digestive symptoms with bloating/diarrhea/fatigue can have many causes, including celiac disease.", "See a clinician for appropriate testing (do not start a gluten-free diet before testing unless advised)."),
    "Irritable Bowel Syndrome": ("IBS can cause abdominal pain with bowel changes. Diet, stress, and sleep can influence symptoms.", "Seek care for red flags: blood in stool, unexplained weight loss, fever, anemia, or persistent nighttime symptoms."),
    "Multiple Sclerosis": ("Neurological symptoms like vision problems, weakness, and dizziness need careful evaluation.", "Please see a clinician/neurologist. Seek urgent care for sudden severe weakness, confusion, or vision loss."),
}


def pretty(s):
    return s.replace("_", " ").strip().title()


def get_profile(label):
    key = label
    if key not in DISEASE_SYMPTOMS and label == "Influenza (Flu)":
        key = "Influenza"
    profile = DISEASE_SYMPTOMS.get(key, {"common": [], "occasional": [], "rare": []})
    typical = list(dict.fromkeys(profile.get("common", []) + profile.get("occasional", []) + profile.get("rare", [])))
    return typical


def triage_for(found, top_prob):
    red = sorted(found.intersection(RED_FLAGS))
    combo = any(c.issubset(found) for c in URGENT_COMBOS)
    if red or combo:
        msg = "Some reported symptoms can be serious (" + ", ".join(pretty(s) for s in (red or ["concerning combination"])) + "). If severe or worsening, seek urgent medical care now."
        return "urgent", "Seek urgent care", msg
    if top_prob >= 0.45:
        return "doctor", "Consider a clinician visit", "Your symptom pattern has a plausible match, but this is not a diagnosis. Consider a clinician visit if symptoms persist, worsen, or concern you."
    return "self_care", "Monitor and self-care", "No urgent red-flag pattern was detected from the symptoms provided. Monitor symptoms, rest, hydrate, and seek care if they worsen or new symptoms appear."


def follow_ups(found, top_label):
    qs = []
    if "fever" in found:
        qs.append("How high is your temperature, and how long have you had the fever?")
    if "cough" in found or "shortness_of_breath" in found:
        qs.append("Is the cough/breathing issue getting worse, and do you have chest pain?")
    if "abdominal_pain" in found or "diarrhea" in found or "vomiting" in found:
        qs.append("Are you able to keep fluids down, and is there any blood in stool or vomit?")
    if "headache" in found:
        qs.append("Did the headache start suddenly, and is it the worst headache you've had?")
    if not qs:
        qs.append("When did these symptoms start, and how severe are they (mild/moderate/severe)?")
    if top_label in {"Major Depression", "Generalized Anxiety"}:
        qs.append("Have these feelings been affecting daily life or sleep for more than 2 weeks?")
    elif top_label == "Type 2 Diabetes" and "frequent_urination" in found:
        qs.append("Have you been able to check your blood sugar recently?")
    elif len(qs) < 3:
        qs.append("Do you have any chronic conditions, medications, or allergies?")
    out = []
    for q in qs:
        if q not in out:
            out.append(q)
    return out[:3]


# -------------------- UI --------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #060b0a;
  --surface: rgba(14, 22, 20, 0.84);
  --surface-solid: #0e1614;
  --surface-raised: #121d1a;
  --line: rgba(167, 243, 208, 0.12);
  --line-strong: rgba(45, 212, 191, 0.34);
  --ink: #eef7f4;
  --muted: #8fa7a0;
  --accent: #2dd4bf;
  --accent-2: #6ee7b7;
  --accent-ink: #04201b;
  --danger: #fb7185;
  --warn: #fbbf24;
  --ok: #34d399;
}

html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: 'Manrope', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp {
  color: var(--ink);
  background:
    radial-gradient(1100px 600px at 88% -12%, rgba(45, 212, 191, 0.13), transparent 58%),
    radial-gradient(900px 520px at -8% 12%, rgba(110, 231, 183, 0.07), transparent 55%),
    linear-gradient(180deg, #060b0a 0%, #08100e 100%);
  background-attachment: fixed;
}
.block-container {
  max-width: 1200px;
  padding-top: 1.4rem;
  padding-bottom: 3rem;
  padding-left: 1.25rem;
  padding-right: 1.25rem;
}
header[data-testid="stHeader"] { display: none; }
#MainMenu, footer { visibility: hidden; }

/* ---------- Animations ---------- */
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
  from { opacity: 0; }
  to { opacity: 1; }
}
@keyframes growBar {
  from { width: 0; }
  to { width: var(--w); }
}
@keyframes popIn {
  from { opacity: 0; transform: scale(0.92) translateY(4px); }
  to { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes pulseRing {
  0% { box-shadow: 0 0 0 0 rgba(45, 212, 191, 0.45); }
  70% { box-shadow: 0 0 0 9px rgba(45, 212, 191, 0); }
  100% { box-shadow: 0 0 0 0 rgba(45, 212, 191, 0); }
}
@keyframes ripple {
  0% { transform: scale(0.85); opacity: 0.7; }
  100% { transform: scale(1.45); opacity: 0; }
}
@keyframes floaty {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-5px); }
}

/* ---------- Top bar ---------- */
.topbar { display: flex; align-items: center; gap: 0.7rem; animation: fadeIn .5s ease both; }
.brand-mark {
  width: 36px; height: 36px; border-radius: 11px; flex: none;
  display: flex; align-items: center; justify-content: center;
  color: var(--accent);
  background: rgba(45, 212, 191, 0.09);
  border: 1px solid rgba(45, 212, 191, 0.22);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
}
.brand-name { font-size: 0.95rem; font-weight: 700; letter-spacing: -0.015em; color: var(--ink); line-height: 1.2; }
.brand-sub { font-size: 0.72rem; color: var(--muted); letter-spacing: 0.02em; }
.top-meta { display: flex; justify-content: flex-end; padding-top: 0.45rem; animation: fadeIn .6s ease both; }
.status-pill {
  display: inline-flex; align-items: center; gap: 0.5rem;
  padding: 0.38rem 0.7rem; border-radius: 999px;
  background: rgba(14, 22, 20, 0.7);
  border: 1px solid var(--line);
  color: #b9cfc8; font-size: 0.72rem; font-weight: 500;
  backdrop-filter: blur(10px);
}
.status-dot {
  width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
  animation: pulseRing 2.4s ease-out infinite;
}

/* ---------- Hero ---------- */
.hero { padding: 2.6rem 0 1.5rem; animation: fadeUp .65s cubic-bezier(.22,1,.36,1) both; }
.eyebrow {
  display: inline-flex; align-items: center; gap: 0.55rem;
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; color: var(--accent);
  padding: 0.34rem 0.7rem; border-radius: 999px;
  background: rgba(45, 212, 191, 0.07);
  border: 1px solid rgba(45, 212, 191, 0.18);
}
.pulse-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); animation: pulseRing 2.2s ease-out infinite; }
.hero h1 {
  font-family: 'Instrument Serif', Georgia, serif;
  font-weight: 400;
  font-size: clamp(2.7rem, 6vw, 4.1rem);
  line-height: 0.99;
  letter-spacing: -0.022em;
  color: var(--ink);
  margin: 1.15rem 0 0.95rem;
}
.hero h1 em { font-style: italic; color: var(--accent); }
.hero-sub { color: #a9c0b9; font-size: 1rem; line-height: 1.68; max-width: 38rem; margin: 0; }
.hero-stats { display: flex; flex-wrap: wrap; gap: 2.2rem; margin-top: 1.7rem; padding-top: 1.15rem; border-top: 1px solid var(--line); max-width: 38rem; }
.stat-value { font-size: 1.02rem; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; }
.stat-label { font-size: 0.66rem; color: var(--muted); letter-spacing: 0.1em; text-transform: uppercase; margin-top: 0.15rem; }

/* ---------- Cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 20px !important;
  padding: 1.2rem 1.25rem !important;
  backdrop-filter: blur(14px);
  box-shadow: 0 1px 0 rgba(255,255,255,0.04) inset, 0 24px 60px -40px rgba(0,0,0,0.8);
  animation: fadeUp .55s cubic-bezier(.22,1,.36,1) both;
  transition: border-color .25s ease, box-shadow .25s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: rgba(45, 212, 191, 0.22) !important;
}

.card-head { display: flex; align-items: flex-start; gap: 0.75rem; margin-bottom: 1rem; }
.step-tag {
  flex: none; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.08em;
  color: var(--accent); background: rgba(45, 212, 191, 0.09);
  border: 1px solid rgba(45, 212, 191, 0.22);
  border-radius: 8px; padding: 0.3rem 0.45rem; line-height: 1; margin-top: 0.1rem;
}
.card-title { font-size: 1.02rem; font-weight: 700; color: var(--ink); letter-spacing: -0.015em; line-height: 1.25; }
.card-sub { font-size: 0.82rem; color: var(--muted); margin-top: 0.18rem; line-height: 1.5; }
.card-status {
  margin-left: auto; flex: none; display: inline-flex; align-items: center; gap: 0.4rem;
  font-size: 0.68rem; font-weight: 600; color: #a9c0b9;
  padding: 0.28rem 0.55rem; border-radius: 999px;
  background: rgba(255,255,255,0.03); border: 1px solid var(--line);
}
.card-status .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
.card-status.live { color: var(--accent); border-color: rgba(45,212,191,.24); background: rgba(45,212,191,.06); }

.section-label {
  font-size: 0.66rem; font-weight: 700; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--muted); margin: 0.85rem 0 0.45rem;
}
.section-label:first-child { margin-top: 0; }
.group-label {
  font-size: 0.64rem; font-weight: 700; letter-spacing: 0.09em;
  text-transform: uppercase; color: #6f8a83; margin: 0.75rem 0 0.3rem;
}
.try-label { font-size: 0.68rem; font-weight: 600; color: #7f9a93; letter-spacing: 0.04em; margin: 0.1rem 0 0.45rem; }

/* ---------- Buttons ---------- */
.stButton > button, [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
  border-radius: 12px !important;
  font-family: 'Manrope', sans-serif !important;
  font-weight: 700 !important;
  font-size: 0.87rem !important;
  min-height: 2.7rem;
  transition: transform .16s ease, background .18s ease, border-color .18s ease, box-shadow .18s ease, color .18s ease !important;
}
.stButton > button:active { transform: translateY(1px) scale(0.992); }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #2dd4bf 0%, #34d399 100%) !important;
  border: 1px solid rgba(45, 212, 191, 0.7) !important;
  color: var(--accent-ink) !important;
  box-shadow: 0 10px 24px -14px rgba(45, 212, 191, 0.75);
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  transform: translateY(-1px);
  filter: brightness(1.06);
  box-shadow: 0 16px 30px -14px rgba(45, 212, 191, 0.85);
  color: var(--accent-ink) !important;
}
.stButton > button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  background: rgba(255, 255, 255, 0.035) !important;
  border: 1px solid var(--line) !important;
  color: #cfe3dd !important;
}
.stButton > button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255, 255, 255, 0.065) !important;
  border-color: rgba(45, 212, 191, 0.3) !important;
  color: #fff !important;
}
.stButton > button:focus:not(:active) {
  box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.22) !important;
}

/* Example prompt chips */
div[class*="st-key-ex_"] button {
  justify-content: flex-start !important;
  text-align: left !important;
  white-space: normal !important;
  min-height: 3.15rem;
  padding: 0.58rem 0.78rem !important;
  font-size: 0.78rem !important;
  font-weight: 500 !important;
  line-height: 1.4 !important;
  color: #b9cfc8 !important;
  background: rgba(255, 255, 255, 0.028) !important;
  border: 1px solid var(--line) !important;
  border-radius: 13px !important;
  box-shadow: none !important;
}
div[class*="st-key-ex_"] button:hover {
  background: rgba(45, 212, 191, 0.08) !important;
  border-color: rgba(45, 212, 191, 0.32) !important;
  color: #dff9f2 !important;
  transform: translateY(-1px);
}
div[class*="st-key-ex_"] button:active { transform: translateY(0) scale(0.992); }
div[class*="st-key-ex_"] button p {
  font-size: 0.78rem !important;
  white-space: normal !important;
  text-align: left !important;
  line-height: 1.4 !important;
  margin: 0 !important;
}

/* ---------- Inputs ---------- */
.stTextArea textarea {
  background: rgba(6, 11, 10, 0.72) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
  border-radius: 14px !important;
  font-family: 'Manrope', sans-serif !important;
  font-size: 0.92rem !important;
  line-height: 1.65 !important;
  padding: 0.9rem 1rem !important;
  transition: border-color .2s ease, box-shadow .2s ease, background .2s ease !important;
  resize: vertical;
}
.stTextArea textarea::placeholder { color: #5f7a73 !important; }
.stTextArea textarea:hover { border-color: rgba(45, 212, 191, 0.22) !important; }
.stTextArea textarea:focus {
  background: rgba(6, 11, 10, 0.9) !important;
  border-color: rgba(45, 212, 191, 0.55) !important;
  box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.12) !important;
}

/* Expanders */
[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  border-radius: 14px !important;
  background: rgba(7, 13, 12, 0.55) !important;
  overflow: hidden;
  transition: border-color .2s ease, background .2s ease;
}
[data-testid="stExpander"]:hover { border-color: rgba(45, 212, 191, 0.22) !important; }
[data-testid="stExpander"] summary {
  padding: 0.66rem 0.85rem !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  color: #b9cfc8 !important;
  transition: background .2s ease, color .2s ease;
}
[data-testid="stExpander"] summary:hover { background: rgba(45, 212, 191, 0.055); color: #eef7f4 !important; }
[data-testid="stExpander"] summary p { font-size: 0.82rem !important; font-weight: 600 !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { padding: 0.15rem 0.85rem 0.85rem; }
[data-testid="stExpander"] summary svg { transition: transform .25s ease; }

[data-testid="stCheckbox"] label p { font-size: 0.79rem !important; color: #b3c9c2 !important; }
[data-testid="stCheckbox"] label:hover p { color: #eef7f4 !important; }

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
  background: rgba(7, 13, 12, 0.65);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.75rem 0.9rem;
  margin-bottom: 0.5rem;
  animation: fadeUp .4s cubic-bezier(.22,1,.36,1) both;
}
[data-testid="stChatMessage"] p { font-size: 0.87rem; line-height: 1.62; color: #d9eae4; }
[data-testid="stChatMessage"] ol, [data-testid="stChatMessage"] ul { font-size: 0.87rem; color: #c4d9d2; }
[data-testid="stChatMessage"] strong { color: #f4fbf8; }

/* ---------- Assessment ---------- */
.scan-orb {
  width: 54px; height: 54px; border-radius: 50%; position: relative;
  display: flex; align-items: center; justify-content: center;
  margin: 0.2rem 0 1rem;
  color: var(--accent);
  border: 1px solid rgba(45, 212, 191, 0.28);
  background: radial-gradient(circle, rgba(45, 212, 191, 0.15), transparent 70%);
  animation: floaty 4s ease-in-out infinite;
}
.scan-orb::before, .scan-orb::after {
  content: ""; position: absolute; inset: -9px; border-radius: 50%;
  border: 1px solid rgba(45, 212, 191, 0.2);
  animation: ripple 2.8s ease-out infinite;
}
.scan-orb::after { animation-delay: 1.4s; }

.empty-lead { font-size: 0.86rem; color: #a9c0b9; line-height: 1.62; margin-bottom: 1rem; }
.empty-steps { display: flex; flex-direction: column; gap: 0.68rem; }
.empty-step { display: flex; align-items: flex-start; gap: 0.62rem; animation: fadeUp .45s both; }
.empty-step:nth-child(2) { animation-delay: .06s; }
.empty-step:nth-child(3) { animation-delay: .12s; }
.empty-step:nth-child(4) { animation-delay: .18s; }
.step-num {
  flex: none; width: 1.35rem; height: 1.35rem; border-radius: 999px;
  background: rgba(45, 212, 191, 0.09); border: 1px solid rgba(45, 212, 191, 0.22);
  color: var(--accent); font-size: 0.66rem; font-weight: 700;
  display: flex; align-items: center; justify-content: center; margin-top: 0.05rem;
}
.step-text { font-size: 0.82rem; color: #b3c9c2; line-height: 1.5; }

.triage {
  border-radius: 14px; padding: 0.85rem 0.95rem; margin-bottom: 0.95rem;
  border: 1px solid; display: flex; gap: 0.7rem; align-items: flex-start;
  animation: fadeUp .45s cubic-bezier(.22,1,.36,1) both;
}
.triage-icon {
  flex: none; width: 1.45rem; height: 1.45rem; border-radius: 999px;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.72rem; font-weight: 800; border: 1px solid currentColor;
  margin-top: 0.02rem;
}
.triage-title { font-weight: 700; font-size: 0.9rem; margin-bottom: 0.12rem; }
.triage-body { font-size: 0.82rem; line-height: 1.55; opacity: 0.92; }
.triage-urgent { background: rgba(251, 113, 133, 0.1); border-color: rgba(251, 113, 133, 0.34); color: #fecdd3; }
.triage-doctor { background: rgba(251, 191, 36, 0.08); border-color: rgba(251, 191, 36, 0.3); color: #fde68a; }
.triage-self_care { background: rgba(52, 211, 153, 0.08); border-color: rgba(52, 211, 153, 0.28); color: #a7f3d0; }

.metric-top { display: flex; align-items: flex-end; justify-content: space-between; gap: 0.75rem; }
.metric-name { font-size: 1.12rem; font-weight: 700; color: var(--ink); line-height: 1.25; letter-spacing: -0.015em; }
.metric-value { font-size: 1.65rem; font-weight: 800; letter-spacing: -0.04em; color: var(--accent); line-height: 1; }
.metric-caption { font-size: 0.66rem; color: var(--muted); margin-top: 0.2rem; text-align: right; letter-spacing: 0.04em; }
.bar-track { height: 8px; background: rgba(255,255,255,0.06); border-radius: 999px; overflow: hidden; margin-top: 0.6rem; }
.bar-fill {
  height: 100%; border-radius: 999px; width: var(--w);
  background: linear-gradient(90deg, #2dd4bf, #6ee7b7);
  box-shadow: 0 0 14px rgba(45, 212, 191, 0.35);
  animation: growBar .9s cubic-bezier(.22,1,.36,1) both;
}

.sugg-row {
  padding: 0.62rem 0; border-bottom: 1px solid rgba(167, 243, 208, 0.08);
  animation: fadeUp .45s cubic-bezier(.22,1,.36,1) both;
}
.sugg-row:nth-child(1) { animation-delay: .04s; }
.sugg-row:nth-child(2) { animation-delay: .09s; }
.sugg-row:nth-child(3) { animation-delay: .14s; }
.sugg-row:nth-child(4) { animation-delay: .19s; }
.sugg-row:nth-child(5) { animation-delay: .24s; }
.sugg-row:last-child { border-bottom: none; padding-bottom: 0; }
.sugg-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; }
.sugg-name { font-size: 0.84rem; font-weight: 600; color: #d9eae4; }
.sugg-pct { font-size: 0.8rem; font-weight: 700; color: var(--accent); }
.sugg-bar { height: 5px; background: rgba(255,255,255,0.055); border-radius: 999px; overflow: hidden; margin-top: 0.38rem; }
.sugg-bar > span {
  display: block; height: 100%; border-radius: 999px; width: var(--w);
  background: rgba(45, 212, 191, 0.65);
  animation: growBar 1s .15s cubic-bezier(.22,1,.36,1) both;
}

.pills { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.35rem; }
.pill {
  display: inline-block; padding: 0.26rem 0.6rem; border-radius: 999px;
  background: rgba(45, 212, 191, 0.07); border: 1px solid rgba(45, 212, 191, 0.18);
  color: #c7f5ec; font-size: 0.72rem; font-weight: 500;
  animation: popIn .35s cubic-bezier(.22,1,.36,1) both;
}

.followup-list { margin: 0.35rem 0 0; padding-left: 1.05rem; }
.followup-list li { font-size: 0.82rem; color: #c4d9d2; line-height: 1.58; margin-bottom: 0.32rem; }
.followup-list li::marker { color: var(--accent); }

.guide-item { padding: 0.55rem 0; border-bottom: 1px solid rgba(167, 243, 208, 0.08); }
.guide-item:last-child { border-bottom: none; padding-bottom: 0; }
.guide-name { font-size: 0.82rem; font-weight: 700; color: #eef7f4; margin-bottom: 0.18rem; }
.guide-text { font-size: 0.78rem; color: #a9c0b9; line-height: 1.55; }
.guide-text b { color: #cfe3dd; font-weight: 600; }

.fineprint { font-size: 0.7rem; color: #6f8a83; line-height: 1.55; margin-top: 0.25rem; }
hr { border-color: rgba(167, 243, 208, 0.09) !important; margin: 0.85rem 0 !important; }

/* Responsive */
@media (max-width: 768px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
  .hero { padding-top: 1.8rem; }
  .hero h1 { font-size: clamp(2.35rem, 10vw, 3.1rem); }
  .hero-stats { gap: 1.4rem; }
  .top-meta { justify-content: flex-start; padding-top: 0.35rem; }
  [data-testid="stVerticalBlockBorderWrapper"] { padding: 1rem 1rem !important; border-radius: 16px !important; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-iteration-count: 1 !important; transition-duration: 0.001ms !important; }
}
</style>
""",
    unsafe_allow_html=True,
)

# -------------------- State --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "symptom_text" not in st.session_state:
    st.session_state["symptom_text"] = ""


def _set_symptom_text(text):
    st.session_state["symptom_text"] = text


def _clear_all():
    st.session_state["symptom_text"] = ""
    st.session_state.messages = []
    st.session_state.last_result = None
    for k in list(st.session_state.keys()):
        if str(k).startswith("sym_"):
            del st.session_state[k]


# -------------------- Top bar --------------------
brand_col, meta_col = st.columns([0.68, 0.32], gap="large")
with brand_col:
    st.markdown(
        '<div class="topbar">'
        '<div class="brand-mark">'
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M2.5 12h4l2.2-5.5 4.1 11 2.2-5.5h6.5"/></svg>'
        '</div>'
        '<div><div class="brand-name">Disease Detector</div>'
        '<div class="brand-sub">AI symptom triage copilot</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
with meta_col:
    st.markdown(
        '<div class="top-meta"><span class="status-pill"><span class="status-dot"></span>'
        'Demo · Not medical advice</span></div>',
        unsafe_allow_html=True,
    )

# -------------------- Hero --------------------
st.markdown(
    '<section class="hero">'
    '<span class="eyebrow"><span class="pulse-dot"></span>Clinical decision support</span>'
    '<h1>Understand your symptoms.<br/><em>Know your next step.</em></h1>'
    '<p class="hero-sub">Describe how you feel in plain language and get ranked possibilities, '
    'red-flag triage, and the follow-up questions that sharpen the picture — all in one pass.</p>'
    '<div class="hero-stats">'
    '<div><div class="stat-value">20</div><div class="stat-label">Conditions</div></div>'
    '<div><div class="stat-value">44</div><div class="stat-label">Symptoms</div></div>'
    '<div><div class="stat-value">Top 5</div><div class="stat-label">Ranked matches</div></div>'
    '<div><div class="stat-value">Instant</div><div class="stat-label">Triage read</div></div>'
    '</div>'
    '</section>',
    unsafe_allow_html=True,
)

left, right = st.columns([0.58, 0.42], gap="large")

# -------------------- Left: symptom composer --------------------
with left:
    with st.container(border=True):
        st.markdown(
            '<div class="card-head"><span class="step-tag">01</span>'
            '<div><div class="card-title">Describe your symptoms</div>'
            '<div class="card-sub">Write naturally, or start from an example below.</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="try-label">Quick start</div>', unsafe_allow_html=True)
        examples = [
            "I have fever, cough, sore throat and fatigue for 2 days.",
            "Runny nose, sneezing, itchy eyes and congestion.",
            "Burning chest pain after meals with bloating and nausea.",
            "I feel anxious, can't sleep, and my muscles are tense.",
        ]
        ex_cols = st.columns(2)
        for i, ex in enumerate(examples):
            ex_cols[i % 2].button(
                ex,
                key=f"ex_{i}",
                use_container_width=True,
                on_click=_set_symptom_text,
                args=(ex,),
            )

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        st.text_area(
            "Describe your symptoms",
            key="symptom_text",
            height=155,
            placeholder="e.g. I've had a fever, dry cough, and fatigue for two days...",
            label_visibility="collapsed",
        )

        selected_manual = []
        with st.expander("Pick symptoms manually (optional)", expanded=False):
            groups = {
                "General": ["fever", "chills", "fatigue", "night_sweats", "weight_loss", "weight_gain"],
                "Respiratory": ["cough", "sore_throat", "runny_nose", "congestion", "sneezing", "shortness_of_breath", "wheezing", "loss_of_smell", "loss_of_taste"],
                "Pain / Neuro": ["headache", "body_ache", "muscle_pain", "muscle_weakness", "muscle_tension", "joint_pain", "joint_swelling", "chest_pain", "facial_pain", "dizziness", "confusion", "vision_problems", "blurred_vision"],
                "Digestive": ["nausea", "vomiting", "diarrhea", "abdominal_pain", "bloating", "constipation", "loss_of_appetite"],
                "Mental / Sleep": ["anxiety", "depression", "sleep_problems"],
                "Other": ["eye_irritation", "increased_thirst", "frequent_urination", "slow_healing", "cold_intolerance", "rash"],
            }
            for gname, items in groups.items():
                st.markdown(f'<div class="group-label">{gname}</div>', unsafe_allow_html=True)
                cols = st.columns(3)
                for i, s in enumerate(items):
                    if s in SYMPTOMS and cols[i % 3].checkbox(pretty(s), key=f"sym_{s}"):
                        selected_manual.append(s)

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        c1, c2, _ = st.columns([0.42, 0.22, 0.36])
        submitted = c1.button("Analyze symptoms →", type="primary", use_container_width=True)
        c2.button("Clear", use_container_width=True, on_click=_clear_all)

        if submitted:
            raw_text = (st.session_state.get("symptom_text") or "").strip()
            found = extract_symptoms(raw_text) if raw_text else set()
            for s in selected_manual:
                if s in SYMPTOMS:
                    found.add(s)

            user_display = raw_text or "(selected symptoms only)"
            if found:
                user_display += "\n\n**Selected/detected symptoms:** " + ", ".join(pretty(s) for s in sorted(found))
            st.session_state.messages.append({"role": "user", "content": user_display})

            if not found:
                assistant_text = (
                    "I couldn't detect recognizable symptoms. Try describing what you're feeling "
                    "(for example: *fever, sore throat, and fatigue for 2 days*) or pick symptoms manually."
                )
                st.session_state.messages.append({"role": "assistant", "content": assistant_text})
                st.session_state.last_result = None
                st.rerun()
            else:
                x = symptoms_to_vector(found, SYMPTOMS)
                probs = model.predict_proba(x)[0]
                top_idx = np.argsort(probs)[::-1][:5]
                top_label = label_encoder.inverse_transform([top_idx[0]])[0]
                top_prob = float(probs[top_idx[0]])
                level, label, triage_msg = triage_for(found, top_prob)

                predictions = []
                for idx in top_idx:
                    disease = label_encoder.inverse_transform([idx])[0]
                    prob = float(probs[idx])
                    typical = get_profile(disease)
                    matched = sorted(set(typical).intersection(found))
                    advice, care = DISEASE_GUIDANCE.get(
                        disease,
                        ("Monitor symptoms and rest/hydrate as appropriate.",
                         "See a clinician if symptoms are severe, persistent, or worsening."),
                    )
                    predictions.append({
                        "disease": disease,
                        "prob": prob,
                        "pct": int(round(prob * 100)),
                        "matched": matched,
                        "advice": advice,
                        "care": care,
                    })

                summary = (
                    f"Based on your symptoms (**{', '.join(pretty(s) for s in sorted(found))}**), "
                    f"the closest match is **{predictions[0]['disease']}** "
                    f"({predictions[0]['pct']}% model confidence). This is a decision-support suggestion, not a medical diagnosis."
                )
                fu = follow_ups(found, top_label)

                lines = [summary, "", f"**Triage:** {label}", triage_msg, "", "**Top possible conditions:**"]
                for i, p in enumerate(predictions[:3], start=1):
                    match_txt = ", ".join(pretty(m) for m in p["matched"]) if p["matched"] else "limited direct overlap"
                    lines.append(f"{i}. **{p['disease']}** ({p['pct']}%) — matched: {match_txt}")
                    lines.append(f"   - {p['advice']} {p['care']}")
                lines.append("")
                lines.append("**Follow-up questions:**")
                for q in fu:
                    lines.append(f"- {q}")
                lines.append("")
                lines.append("_Demo only — not medical advice or diagnosis. If symptoms are severe or you feel unsafe, seek urgent medical care._")

                st.session_state.messages.append({"role": "assistant", "content": "\n".join(lines)})
                st.session_state.last_result = {
                    "found": sorted(found),
                    "level": level,
                    "label": label,
                    "triage_msg": triage_msg,
                    "predictions": predictions,
                    "follow_ups": fu,
                }
                st.rerun()

    if st.session_state.messages:
        st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
        with st.expander(f"Conversation · {len(st.session_state.messages)} messages", expanded=True):
            for msg in st.session_state.messages:
                avatar = "🩺" if msg["role"] == "assistant" else "🙂"
                with st.chat_message(msg["role"], avatar=avatar):
                    st.markdown(msg["content"])

# -------------------- Right: assessment --------------------
with right:
    with st.container(border=True):
        res = st.session_state.last_result
        status_html = (
            '<span class="card-status live"><span class="dot"></span>Ready</span>'
            if res else
            '<span class="card-status"><span class="dot"></span>Awaiting input</span>'
        )
        st.markdown(
            '<div class="card-head"><span class="step-tag">02</span>'
            '<div><div class="card-title">Assessment</div>'
            '<div class="card-sub">Triage, ranked matches, and next steps.</div></div>'
            + status_html + '</div>',
            unsafe_allow_html=True,
        )

        if not res:
            st.markdown(
                '<div class="scan-orb">'
                '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
                '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.2-3.2"/></svg>'
                '</div>'
                '<div class="empty-lead">Your assessment will appear here once you submit symptoms. '
                'Here is what you get:</div>'
                '<div class="empty-steps">'
                '<div class="empty-step"><span class="step-num">1</span><span class="step-text">Symptom extraction from plain language</span></div>'
                '<div class="empty-step"><span class="step-num">2</span><span class="step-text">Ranked condition suggestions with confidence</span></div>'
                '<div class="empty-step"><span class="step-num">3</span><span class="step-text">Red-flag triage and next-step guidance</span></div>'
                '<div class="empty-step"><span class="step-num">4</span><span class="step-text">Follow-up questions to refine the result</span></div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            icon = {"urgent": "!", "doctor": "i", "self_care": "✓"}.get(res["level"], "i")
            st.markdown(
                f'<div class="triage triage-{res["level"]}">'
                f'<div class="triage-icon">{icon}</div>'
                f'<div><div class="triage-title">{res["label"]}</div>'
                f'<div class="triage-body">{res["triage_msg"]}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            top = res["predictions"][0]
            st.markdown(
                '<div class="section-label">Top match</div>'
                f'<div class="metric-top">'
                f'<div><div class="metric-name">{top["disease"]}</div></div>'
                f'<div><div class="metric-value">{top["pct"]}%</div>'
                f'<div class="metric-caption">model confidence</div></div>'
                f'</div>'
                f'<div class="bar-track"><div class="bar-fill" style="--w:{max(3, top["pct"])}%"></div></div>',
                unsafe_allow_html=True,
            )

            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Other possible conditions</div>', unsafe_allow_html=True)
            sugg_html = ""
            for p in res["predictions"]:
                sugg_html += (
                    f'<div class="sugg-row">'
                    f'<div class="sugg-head"><span class="sugg-name">{p["disease"]}</span>'
                    f'<span class="sugg-pct">{p["pct"]}%</span></div>'
                    f'<div class="sugg-bar"><span style="--w:{max(3, p["pct"])}%"></span></div>'
                    f'</div>'
                )
            st.markdown(sugg_html, unsafe_allow_html=True)

            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Detected symptoms</div>', unsafe_allow_html=True)
            pills = ""
            for i, s in enumerate(res["found"]):
                pills += f'<span class="pill" style="animation-delay:{min(i * 0.04, 0.4):.2f}s">{pretty(s)}</span>'
            if not pills:
                pills = '<span class="step-text">None</span>'
            st.markdown(f'<div class="pills">{pills}</div>', unsafe_allow_html=True)

            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Follow-up questions</div>', unsafe_allow_html=True)
            fu_html = "".join(f"<li>{q}</li>" for q in res["follow_ups"])
            st.markdown(f'<ul class="followup-list">{fu_html}</ul>', unsafe_allow_html=True)

            with st.expander("Condition guidance", expanded=False):
                guide_html = ""
                for p in res["predictions"][:3]:
                    match_txt = ", ".join(pretty(m) for m in p["matched"]) if p["matched"] else "limited direct overlap"
                    guide_html += (
                        f'<div class="guide-item">'
                        f'<div class="guide-name">{p["disease"]} · {p["pct"]}%</div>'
                        f'<div class="guide-text"><b>Matched:</b> {match_txt}<br/>'
                        f'<b>What helps:</b> {p["advice"]}<br/>'
                        f'<b>When to seek care:</b> {p["care"]}</div>'
                        f'</div>'
                    )
                st.markdown(guide_html, unsafe_allow_html=True)

            with st.expander("Matched symptoms by condition", expanded=False):
                rows = ""
                for p in res["predictions"][:5]:
                    inner = "".join(f'<span class="pill">{pretty(m)}</span>' for m in p["matched"]) or '<span class="step-text">Limited direct overlap</span>'
                    rows += (
                        f'<div class="guide-item"><div class="guide-name">{p["disease"]}</div>'
                        f'<div class="pills">{inner}</div></div>'
                    )
                st.markdown(rows, unsafe_allow_html=True)

        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown(
            '<div class="fineprint">Uses a synthetic-data demo model (RandomForest). It can be wrong. '
            'Always consult a qualified healthcare professional for diagnosis or treatment.</div>',
            unsafe_allow_html=True,
        )
