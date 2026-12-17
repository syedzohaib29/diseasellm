import streamlit as st
import pickle
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from diseases_symptoms_mapping import DISEASE_SYMPTOMS

BUNDLE_FILE = "model_bundle.pkl"

st.set_page_config(
    page_title="Disease Detector | AI Symptom Checker",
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #f5f7f6;
  --surface: #ffffff;
  --ink: #0f172a;
  --muted: #64748b;
  --line: #e2e8f0;
  --accent: #0f766e;
  --accent-soft: #ecfdf5;
}

html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp { background: var(--bg); color: var(--ink); }
.block-container {
  max-width: 1180px;
  padding-top: 1.5rem;
  padding-bottom: 3rem;
  padding-left: 1.25rem;
  padding-right: 1.25rem;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* Header */
.badge {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.32rem 0.68rem; border-radius: 999px;
  background: var(--accent-soft); color: var(--accent);
  border: 1px solid #a7f3d0;
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
}
.badge-dot { width: 6px; height: 6px; border-radius: 999px; background: var(--accent); }
.hero-title {
  font-size: 2.5rem; line-height: 1.08; letter-spacing: -0.035em;
  font-weight: 800; color: var(--ink); margin: 0.85rem 0 0.55rem;
}
.hero-sub { color: #475569; font-size: 0.98rem; line-height: 1.65; max-width: 40rem; margin: 0; }

.safety-title {
  display: flex; align-items: center; gap: 0.45rem;
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em;
  text-transform: uppercase; color: #64748b; margin-bottom: 0.35rem;
}
.safety-text { font-size: 0.82rem; line-height: 1.55; color: #475569; }

/* Cards (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 18px !important;
  padding: 1.15rem 1.2rem !important;
  box-shadow: 0 1px 2px rgba(15,23,42,.03), 0 12px 28px -24px rgba(15,23,42,.25);
}

.section-label {
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.09em;
  text-transform: uppercase; color: #64748b; margin-bottom: 0.3rem;
}
.section-help { font-size: 0.88rem; color: #64748b; line-height: 1.55; margin-bottom: 0.85rem; }
.group-label {
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.07em;
  text-transform: uppercase; color: #94a3b8; margin: 0.75rem 0 0.3rem;
}

/* Buttons */
.stButton > button, [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
  border-radius: 11px !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
  min-height: 2.65rem;
  transition: background-color .15s ease, border-color .15s ease, transform .15s ease, box-shadow .15s ease;
}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: var(--accent) !important; border: 1px solid var(--accent) !important; color: #fff !important;
  box-shadow: 0 8px 18px -12px rgba(15,118,110,.85);
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: #0d625b !important; border-color: #0d625b !important; color: #fff !important; transform: translateY(-1px);
}
.stButton > button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  background: #fff !important; border: 1px solid #cbd5e1 !important; color: #0f172a !important;
}
.stButton > button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {
  background: #f8fafc !important; border-color: #94a3b8 !important; color: #0f172a !important;
}
.stButton > button:focus:not(:active) {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(15,118,110,.18) !important;
}

/* Example prompt chips */
div[class*="st-key-ex_"] button {
  justify-content: flex-start !important;
  text-align: left !important;
  white-space: normal !important;
  min-height: 3.1rem;
  padding: 0.55rem 0.75rem !important;
  font-size: 0.79rem !important;
  font-weight: 500 !important;
  line-height: 1.35 !important;
  color: #334155 !important;
  background: #f8fafc !important;
  border: 1px solid #e2e8f0 !important;
  box-shadow: none !important;
}
div[class*="st-key-ex_"] button:hover {
  background: #f0fdfa !important;
  border-color: #99f6e4 !important;
  color: #115e59 !important;
  transform: none !important;
}
div[class*="st-key-ex_"] button p {
  font-size: 0.79rem !important;
  white-space: normal !important;
  text-align: left !important;
  line-height: 1.35 !important;
  margin: 0 !important;
}

/* Inputs */
.stTextArea textarea {
  background: #fff !important; color: var(--ink) !important;
  border: 1px solid #cbd5e1 !important; border-radius: 12px !important;
  font-size: 0.93rem !important; line-height: 1.6 !important;
  padding: 0.85rem 0.95rem !important;
}
.stTextArea textarea::placeholder { color: #94a3b8 !important; }
.stTextArea textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(15,118,110,.14) !important;
}
[data-testid="stExpander"] {
  border: 1px solid #e2e8f0 !important;
  border-radius: 12px !important;
  background: #f8fafc !important;
  margin-top: 0.65rem;
}
[data-testid="stExpander"] summary { font-size: 0.84rem; font-weight: 600; color: #475569; }
[data-testid="stCheckbox"] label p { font-size: 0.8rem !important; color: #334155; }

/* Chat */
[data-testid="stChatMessage"] {
  background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px;
  padding: 0.7rem 0.85rem; margin-bottom: 0.45rem;
}
[data-testid="stChatMessage"] p { font-size: 0.88rem; line-height: 1.6; }
[data-testid="stChatMessage"] ol, [data-testid="stChatMessage"] ul { font-size: 0.88rem; }

/* Assessment */
.triage { border-radius: 12px; padding: 0.85rem 0.95rem; margin-bottom: 0.9rem; border: 1px solid; }
.triage-title { font-weight: 700; font-size: 0.9rem; margin-bottom: 0.15rem; }
.triage-body { font-size: 0.83rem; line-height: 1.55; opacity: 0.92; }
.triage-urgent { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
.triage-doctor { background: #fffbeb; border-color: #fde68a; color: #92400e; }
.triage-self_care { background: #ecfdf5; border-color: #a7f3d0; color: #065f46; }

.metric-top { display: flex; align-items: flex-end; justify-content: space-between; gap: 0.75rem; }
.metric-name { font-size: 1.08rem; font-weight: 700; color: var(--ink); line-height: 1.25; }
.metric-value { font-size: 1.5rem; font-weight: 800; letter-spacing: -0.03em; color: var(--accent); line-height: 1; }
.metric-caption { font-size: 0.7rem; color: #94a3b8; margin-top: 0.15rem; text-align: right; }
.bar-track { height: 8px; background: #f1f5f9; border-radius: 999px; overflow: hidden; margin-top: 0.55rem; }
.bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #14b8a6, #0f766e); }

.sugg-row { padding: 0.6rem 0; border-bottom: 1px solid #f1f5f9; }
.sugg-row:last-child { border-bottom: none; padding-bottom: 0; }
.sugg-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; }
.sugg-name { font-size: 0.85rem; font-weight: 600; color: #1e293b; }
.sugg-pct { font-size: 0.82rem; font-weight: 700; color: var(--accent); }
.sugg-bar { height: 5px; background: #f1f5f9; border-radius: 999px; overflow: hidden; margin-top: 0.35rem; }
.sugg-bar > span { display: block; height: 100%; border-radius: 999px; background: #5eead4; }

.pills { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.3rem; }
.pill {
  display: inline-block; padding: 0.24rem 0.56rem; border-radius: 999px;
  background: #f1f5f9; border: 1px solid #e2e8f0; color: #334155;
  font-size: 0.73rem; font-weight: 500;
}

.empty-lead { font-size: 0.86rem; color: #64748b; line-height: 1.6; margin-bottom: 0.85rem; }
.empty-steps { display: flex; flex-direction: column; gap: 0.65rem; }
.empty-step { display: flex; align-items: flex-start; gap: 0.6rem; }
.step-num {
  flex: none; width: 1.35rem; height: 1.35rem; border-radius: 999px;
  background: var(--accent-soft); border: 1px solid #a7f3d0; color: var(--accent);
  font-size: 0.68rem; font-weight: 700; display: flex; align-items: center; justify-content: center;
  margin-top: 0.05rem;
}
.step-text { font-size: 0.83rem; color: #475569; line-height: 1.5; }

.followup-list { margin: 0.3rem 0 0; padding-left: 1.05rem; }
.followup-list li { font-size: 0.83rem; color: #334155; line-height: 1.55; margin-bottom: 0.3rem; }
.fineprint { font-size: 0.73rem; color: #94a3b8; line-height: 1.55; margin-top: 0.75rem; }
hr { border-color: #f1f5f9 !important; margin: 0.8rem 0 !important; }
</style>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "symptom_text" not in st.session_state:
    st.session_state["symptom_text"] = ""

# -------------------- Header --------------------
head_left, head_right = st.columns([0.68, 0.32], gap="large")
with head_left:
    st.markdown(
        '<span class="badge"><span class="badge-dot"></span>AI-assisted health triage</span>'
        '<div class="hero-title">Disease Detector</div>'
        '<p class="hero-sub">Describe your symptoms in plain language. Get likely condition matches, '
        'clear triage guidance, and follow-up questions to refine the picture.</p>',
        unsafe_allow_html=True,
    )
with head_right:
    with st.container(border=True):
        st.markdown(
            '<div class="safety-title">Safety notice</div>'
            '<div class="safety-text">Demo only — not medical advice or a diagnosis. '
            'For severe symptoms or emergencies, seek urgent medical care.</div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

left, right = st.columns([0.6, 0.4], gap="large")

with left:
    with st.container(border=True):
        st.markdown(
            '<div class="section-label">Symptom check</div>'
            '<div class="section-help">Describe how you feel in your own words — or pick an example to start.</div>',
            unsafe_allow_html=True,
        )

        examples = [
            "I have fever, cough, sore throat and fatigue for 2 days.",
            "Runny nose, sneezing, itchy eyes and congestion.",
            "Burning chest pain after meals with bloating and nausea.",
            "I feel anxious, can't sleep, and my muscles are tense.",
        ]
        ex_cols = st.columns(2)
        for i, ex in enumerate(examples):
            if ex_cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state["symptom_text"] = ex
                st.rerun()

        st.text_area(
            "Describe your symptoms",
            key="symptom_text",
            height=150,
            placeholder="e.g. I've had a fever, dry cough, and fatigue for two days...",
            label_visibility="collapsed",
        )

        selected_manual = []
        with st.expander("Select symptoms manually (optional)", expanded=False):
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

        c1, c2, _ = st.columns([0.34, 0.2, 0.46])
        submitted = c1.button("Analyze symptoms", type="primary", use_container_width=True)
        clear = c2.button("Clear", use_container_width=True)

        if clear:
            st.session_state.messages = []
            st.session_state.last_result = None
            st.session_state["symptom_text"] = ""
            for k in list(st.session_state.keys()):
                if str(k).startswith("sym_"):
                    del st.session_state[k]
            st.rerun()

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
                    "(for example: *fever, sore throat, and fatigue for 2 days*) or select symptoms manually."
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
        st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="section-label">Conversation</div>', unsafe_allow_html=True)
            for msg in st.session_state.messages:
                avatar = "🩺" if msg["role"] == "assistant" else "🙂"
                with st.chat_message(msg["role"], avatar=avatar):
                    st.markdown(msg["content"])

with right:
    with st.container(border=True):
        st.markdown('<div class="section-label">Assessment panel</div>', unsafe_allow_html=True)
        res = st.session_state.last_result

        if not res:
            st.markdown(
                '<div class="empty-lead">Your assessment summary, top matches, and care guidance '
                'will appear here after you submit symptoms.</div>'
                '<div class="empty-steps">'
                '<div class="empty-step"><span class="step-num">1</span><span class="step-text">Symptom extraction from plain language</span></div>'
                '<div class="empty-step"><span class="step-num">2</span><span class="step-text">Ranked condition suggestions with confidence</span></div>'
                '<div class="empty-step"><span class="step-num">3</span><span class="step-text">Red-flag triage and next-step guidance</span></div>'
                '<div class="empty-step"><span class="step-num">4</span><span class="step-text">Follow-up questions to refine the result</span></div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="triage triage-{res["level"]}">'
                f'<div class="triage-title">{res["label"]}</div>'
                f'<div class="triage-body">{res["triage_msg"]}</div>'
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
                f'<div class="bar-track"><div class="bar-fill" style="width:{max(3, top["pct"])}%"></div></div>',
                unsafe_allow_html=True,
            )

            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">All suggestions</div>', unsafe_allow_html=True)
            sugg_html = ""
            for p in res["predictions"]:
                sugg_html += (
                    f'<div class="sugg-row">'
                    f'<div class="sugg-head"><span class="sugg-name">{p["disease"]}</span>'
                    f'<span class="sugg-pct">{p["pct"]}%</span></div>'
                    f'<div class="sugg-bar"><span style="width:{max(3, p["pct"])}%"></span></div>'
                    f'</div>'
                )
            st.markdown(sugg_html, unsafe_allow_html=True)

            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Detected symptoms</div>', unsafe_allow_html=True)
            pills = "".join(f'<span class="pill">{pretty(s)}</span>' for s in res["found"]) or '<span class="step-text">None</span>'
            st.markdown(f'<div class="pills">{pills}</div>', unsafe_allow_html=True)

            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Follow-up questions</div>', unsafe_allow_html=True)
            fu_html = "".join(f"<li>{q}</li>" for q in res["follow_ups"])
            st.markdown(f'<ul class="followup-list">{fu_html}</ul>', unsafe_allow_html=True)

        st.markdown(
            '<div class="fineprint">This tool uses a synthetic-data demo model (RandomForest). '
            'It can be wrong. Always consult a qualified healthcare professional for diagnosis or treatment.</div>',
            unsafe_allow_html=True,
        )
