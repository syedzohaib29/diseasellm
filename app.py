import streamlit as st
import pickle
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from diseases_symptoms_mapping import DISEASE_SYMPTOMS

BUNDLE_FILE = "model_bundle.pkl"

st.set_page_config(
    page_title="Disease Detector | AI Symptom Triage",
    page_icon="static/favicon.png",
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
@font-face {
  font-family: 'Archivo';
  src: url('/app/static/archivo-latin-var.woff2') format('woff2');
  font-weight: 400 800;
  font-style: normal;
  font-display: swap;
}
@font-face {
  font-family: 'IBM Plex Mono';
  src: url('/app/static/plex-mono-500-latin.woff2') format('woff2');
  font-weight: 500;
  font-style: normal;
  font-display: swap;
}

:root {
  --paper: #f2efe5;
  --sheet: #fbf9f2;
  --sheet-alt: #f5f2e8;
  --field: #fffdf7;
  --ink: #141816;
  --ink-soft: #333b36;
  --muted: #5a625b;
  --line: #d8d2c4;
  --line-strong: #9a9282;
  --signal: #b23a24;
  --signal-deep: #8e2a17;
  --mono: 'IBM Plex Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace;
}

html { font-size: 16px; }
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Archivo', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
body { background: var(--paper); }
/* Document-level scroll so the page behaves like a normal long page */
html, body, #root {
  height: auto !important;
  min-height: 100vh !important;
  overflow: visible !important;
}
.stApp, [data-testid="stAppViewContainer"] {
  background: var(--paper) !important;
  color: var(--ink) !important;
  position: relative !important;
  height: auto !important;
  min-height: 100vh !important;
  overflow: visible !important;
}
[data-testid="stMain"] {
  height: auto !important;
  overflow: visible !important;
}
::selection { background: var(--signal); color: #fff; }
header[data-testid="stHeader"] { display: none !important; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stHeaderActionElements"] { display: none !important; }
.block-container {
  max-width: 1280px !important;
  padding: 0 2rem 4rem !important;
}
.stMarkdown p:last-child { margin-bottom: 0; }

/* Top bar */
.site-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1.5rem;
  padding: 1.15rem 0;
  border-bottom: 1px solid var(--line-strong);
}
.brand { display: flex; align-items: center; gap: .7rem; }
.brand-mark {
  position: relative;
  width: 30px; height: 30px; flex: none;
  display: flex; align-items: center; justify-content: center;
  background: var(--ink); color: var(--sheet);
  border-radius: 2px;
}
.brand-mark::after {
  content: "";
  position: absolute; top: -3px; right: -3px;
  width: 8px; height: 8px; background: var(--signal);
}
.brand-name { font-size: 1rem; font-weight: 700; letter-spacing: -.015em; color: var(--ink); }
.brand-sub {
  font-family: var(--mono); font-size: .66rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .1em; color: var(--muted);
  padding-left: .7rem; border-left: 1px solid var(--line-strong);
}
.head-note {
  font-family: var(--mono); font-size: .66rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .08em; color: var(--muted);
  text-align: right;
}

/* Masthead */
.masthead {
  display: grid;
  grid-template-columns: minmax(0, 1.5fr) minmax(300px, .82fr);
  gap: 3rem;
  align-items: end;
  padding: 3.1rem 0 2.5rem;
  border-bottom: 1px solid var(--line);
}
.kicker {
  display: flex; align-items: center; gap: .55rem;
  font-family: var(--mono); font-size: .68rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .13em; color: var(--muted);
}
.kicker-mark { width: 8px; height: 8px; background: var(--signal); display: inline-block; }
.masthead h1 {
  margin: 1rem 0 0;
  max-width: 14ch;
  font-size: clamp(3.2rem, 6.4vw, 5.7rem);
  font-weight: 780;
  line-height: .92;
  letter-spacing: -.045em;
  color: var(--ink);
}
.masthead h1 [data-heading-text] > span { color: var(--signal); }
.masthead-side { padding-bottom: .2rem; }
.lede {
  margin: 0 0 1.45rem;
  max-width: 34rem;
  font-size: 1.02rem;
  line-height: 1.62;
  color: var(--ink-soft);
}
.specs {
  display: grid; grid-template-columns: 1fr 1fr;
  margin: 0; border-top: 1px solid var(--ink);
}
.specs > div { padding: .68rem 0 .58rem; border-bottom: 1px solid var(--line); }
.specs > div:nth-child(odd) { padding-right: 1rem; border-right: 1px solid var(--line); }
.specs > div:nth-child(even) { padding-left: 1rem; }
.specs dt {
  margin: 0 0 .2rem;
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .1em; color: var(--muted);
}
.specs dd { margin: 0; font-size: 1.15rem; font-weight: 700; letter-spacing: -.02em; color: var(--ink); }

/* Sheets */
.st-key-intake_sheet,
.st-key-readout_sheet {
  background: var(--sheet) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 2px !important;
  padding: 1.5rem 1.5rem 1.45rem !important;
  box-shadow: 5px 5px 0 rgba(20, 24, 22, .06) !important;
}
.sheet-head {
  display: flex; justify-content: space-between; align-items: flex-start;
  gap: 1rem; padding-bottom: .95rem; margin-bottom: 1rem;
  border-bottom: 1px solid var(--line);
}
.sheet-kicker {
  display: flex; align-items: center; gap: .5rem;
  margin-bottom: .32rem;
  font-family: var(--mono); font-size: .65rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .11em; color: var(--signal);
}
.sheet-kicker::before { content: ""; width: 14px; height: 2px; background: var(--signal); display: inline-block; }
.sheet-title {
  margin: 0;
  font-size: 1.55rem; font-weight: 730;
  line-height: 1.08; letter-spacing: -.032em; color: var(--ink);
}
.sheet-help { margin: 0 0 1.05rem !important; font-size: .97rem; line-height: 1.55; color: var(--muted); }
.status {
  display: inline-flex; align-items: center; gap: .42rem; flex: none;
  padding: .36rem .55rem;
  border: 1px solid var(--line-strong); border-radius: 2px;
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .08em; color: var(--ink-soft);
  white-space: nowrap;
}
.status-mark { width: 6px; height: 6px; background: var(--muted); display: inline-block; }
.status.live { border-color: var(--ink); color: var(--ink); }
.status.live .status-mark { background: var(--signal); }

/* Text area */
[data-testid="stTextArea"] label {
  margin-bottom: .4rem !important;
  display: block;
}
[data-testid="stTextArea"] label p {
  font-family: var(--mono) !important;
  font-size: .66rem !important; font-weight: 500 !important;
  text-transform: uppercase; letter-spacing: .1em;
  color: var(--ink-soft) !important;
}
.stTextArea textarea {
  background: var(--field) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 2px !important;
  font-family: 'Archivo', sans-serif !important;
  font-size: 1rem !important;
  line-height: 1.55 !important;
  padding: .85rem .95rem !important;
  box-shadow: inset 0 1px 2px rgba(20, 24, 22, .04) !important;
  transition: border-color .16s ease, box-shadow .16s ease !important;
  resize: vertical;
}
.stTextArea textarea::placeholder { color: #747b73 !important; }
.stTextArea textarea:hover { border-color: var(--ink) !important; }
.stTextArea textarea:focus {
  border-color: var(--signal) !important;
  outline: 2px solid var(--signal) !important;
  outline-offset: 1px !important;
  box-shadow: 0 0 0 4px rgba(178, 58, 36, .12) !important;
}

/* Quick start rows */
.micro-label {
  display: flex; align-items: center; gap: .6rem;
  margin: 1rem 0 .25rem;
  font-family: var(--mono); font-size: .63rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .1em; color: var(--muted);
}
.micro-label::after { content: ""; flex: 1; height: 1px; background: var(--line); }
[class*="st-key-quick_rows"] { gap: 0 !important; }
div[class*="st-key-ex_"] button {
  display: flex !important;
  align-items: center; justify-content: space-between !important;
  width: 100%;
  min-height: 2.85rem;
  padding: .62rem .7rem !important;
  text-align: left !important; white-space: normal !important;
  background: transparent !important;
  border: 0 !important;
  border-bottom: 1px solid var(--line) !important;
  border-radius: 0 !important;
  box-shadow: none !important;
  color: var(--ink) !important;
  font-family: 'Archivo', sans-serif !important;
  font-weight: 500 !important; font-size: .94rem !important;
  transition: background .16s ease, transform .16s ease, border-color .16s ease !important;
}
div[class*="st-key-ex_"] button p {
  margin: 0 !important;
  font-size: .94rem !important; font-weight: 500 !important;
  line-height: 1.35 !important; text-align: left !important;
  white-space: normal !important; color: inherit !important;
}
div[class*="st-key-ex_"] button::after {
  content: "\\2192";
  flex: none; margin-left: 1rem;
  font-family: var(--mono); font-size: .82rem; color: var(--muted);
  transition: transform .16s ease, color .16s ease;
}
div[class*="st-key-ex_"] button:hover {
  background: var(--sheet-alt) !important;
  border-bottom-color: var(--line-strong) !important;
  transform: translateX(3px);
  color: var(--ink) !important;
}
div[class*="st-key-ex_"] button:hover::after { transform: translateX(3px); color: var(--signal); }
div[class*="st-key-ex_"] button:active { transform: translateX(1px); }

/* Buttons */
.stButton > button, [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
  min-height: 2.9rem;
  border-radius: 2px !important;
  font-family: 'Archivo', sans-serif !important;
  font-weight: 650 !important;
  font-size: .95rem !important;
  letter-spacing: -.005em;
  transition: background .16s ease, color .16s ease, border-color .16s ease, transform .16s ease !important;
}
.stButton > button:active { transform: translateY(1px) !important; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: var(--ink) !important;
  border: 1px solid var(--ink) !important;
  color: var(--sheet) !important;
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: var(--signal) !important;
  border-color: var(--signal) !important;
  color: #fff !important;
  transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  background: transparent !important;
  border: 1px solid var(--line-strong) !important;
  color: var(--ink) !important;
}
.stButton > button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {
  background: var(--sheet-alt) !important;
  border-color: var(--ink) !important;
  color: var(--ink) !important;
  transform: translateY(-1px) !important;
}

/* Focus visibility */
button:focus-visible, a:focus-visible, summary:focus-visible, input:focus-visible,
textarea:focus-visible, [role="checkbox"]:focus-visible, [role="button"]:focus-visible {
  outline: 2px solid var(--signal) !important;
  outline-offset: 2px !important;
}
a[data-testid="stSkipToContent"]:focus,
a[data-testid="stSkipToContent"]:focus-visible {
  display: inline-flex !important;
  align-items: center;
  min-height: 44px;
  padding: .65rem 1rem !important;
  border-radius: 2px;
  background: var(--ink) !important;
  color: var(--sheet) !important;
  font-family: var(--mono) !important;
  font-size: .68rem !important;
  font-weight: 500 !important;
  letter-spacing: .06em;
  text-transform: uppercase;
  text-decoration: none !important;
  outline: 2px solid var(--signal) !important;
  outline-offset: 2px !important;
}

/* Checkboxes and expanders */
[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  border-radius: 2px !important;
  background: transparent !important;
  box-shadow: none !important;
}
[data-testid="stExpander"] details { background: transparent !important; }
[data-testid="stExpander"] summary {
  padding: .68rem .82rem !important;
  font-family: 'Archivo', sans-serif !important;
  transition: background .16s ease !important;
}
[data-testid="stExpander"] summary:hover { background: var(--sheet-alt) !important; }
[data-testid="stExpander"] summary p {
  font-size: .9rem !important; font-weight: 600 !important; color: var(--ink) !important;
}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { padding: .1rem .82rem .85rem; }
.group-label {
  margin: .85rem 0 .15rem; padding-bottom: .3rem;
  border-bottom: 1px solid var(--line);
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .1em; color: var(--muted);
}
.group-label:first-of-type { margin-top: .35rem; }
[data-testid="stCheckbox"] label { align-items: center; }
[data-testid="stCheckbox"] label p {
  font-family: 'Archivo', sans-serif !important;
  font-size: .9rem !important; font-weight: 400 !important; color: var(--ink-soft) !important;
}
[data-testid="stCheckbox"] label:hover p { color: var(--ink) !important; }

/* Transcript */
.msg-head {
  display: flex; align-items: center; gap: .6rem;
  margin: .95rem 0 .4rem;
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .1em; color: var(--muted);
}
.msg-head::after { content: ""; flex: 1; height: 1px; background: var(--line); }
[class*="st-key-msg_"] {
  margin-bottom: .85rem;
  padding-left: .85rem;
  border-left: 2px solid var(--line-strong);
}
[class*="st-key-msg_"][class*="assistant"] { border-left-color: var(--signal); }
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] p,
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] li {
  font-size: .93rem !important;
  line-height: 1.55 !important;
  color: var(--ink-soft) !important;
}
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] strong { color: var(--ink) !important; }
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] ol,
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] ul { margin-top: .35rem; }

/* Empty readout */
.empty-symbol {
  width: 34px; height: 34px;
  display: flex; align-items: center; justify-content: center;
  margin-bottom: 1rem;
  border: 2px solid var(--signal); border-radius: 2px;
  font-family: var(--mono); font-size: 1.1rem; color: var(--signal);
}
.empty-title {
  margin: 0 0 .55rem;
  font-size: 1.75rem; font-weight: 720;
  line-height: 1.05; letter-spacing: -.035em; color: var(--ink);
}
.empty-lede { margin: 0 0 1rem; font-size: .93rem; line-height: 1.55; color: var(--muted); }
.legend { list-style: none; margin: 0; padding: 0; border-top: 1px solid var(--ink); }
.legend li {
  display: grid; grid-template-columns: 104px minmax(0, 1fr);
  gap: .75rem; align-items: baseline;
  padding: .65rem 0; border-bottom: 1px solid var(--line);
}
.legend-key {
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .08em; color: var(--signal);
}
.legend-val { font-size: .9rem; line-height: 1.4; color: var(--ink-soft); }

/* Result readout */
.triage {
  margin-bottom: .35rem;
  padding: .85rem .95rem;
  border: 1px solid; border-left-width: 4px; border-radius: 2px;
  animation: settle .28s cubic-bezier(.2,.7,.2,1) both;
}
.triage-meta {
  display: flex; justify-content: space-between; gap: .75rem;
  margin-bottom: .35rem;
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .09em;
}
.triage-msg { margin: 0; font-size: .97rem; font-weight: 500; line-height: 1.5; }
.triage-urgent { background: #f3ddd5; border-color: #b3261e; color: #6e1d0f; }
.triage-doctor { background: #f3e5c4; border-color: #9a6200; color: #5e3b00; }
.triage-self_care { background: #dde9de; border-color: #1f5e46; color: #143f30; }

.read-section { padding: 1.05rem 0; border-top: 1px solid var(--line); }
.read-section:first-child { border-top: 0; padding-top: .15rem; }
.read-section:last-child { padding-bottom: 0; }
.section-label {
  display: flex; align-items: center; gap: .5rem;
  margin-bottom: .6rem;
  font-family: var(--mono); font-size: .63rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .11em; color: var(--muted);
}
.match-top {
  display: flex; justify-content: space-between; align-items: flex-end;
  gap: 1rem; margin-bottom: .8rem;
}
.match-name {
  font-size: 1.7rem; font-weight: 740;
  line-height: 1.05; letter-spacing: -.035em; color: var(--ink);
  overflow-wrap: anywhere;
}
.match-score { display: flex; align-items: baseline; flex: none; color: var(--ink); }
.score-num { font-size: 2.4rem; font-weight: 740; line-height: .88; letter-spacing: -.05em; }
.score-unit { margin-left: .15rem; font-family: var(--mono); font-size: .82rem; color: var(--muted); }
.ruler {
  height: 8px; overflow: hidden;
  background: #e4dfd2;
  border: 1px solid var(--line);
  border-radius: 1px;
}
.ruler-fill {
  height: 100%; width: var(--w);
  background: var(--ink);
  animation: growBar .7s cubic-bezier(.2,.7,.2,1) both;
}
.ruler-scale {
  display: flex; justify-content: space-between;
  margin-top: .32rem;
  font-family: var(--mono); font-size: .59rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
}
.match-note { margin: .7rem 0 0; font-size: .83rem; line-height: 1.45; color: var(--muted); }

.rank-row {
  display: grid; grid-template-columns: minmax(0, 1fr) 82px 42px;
  align-items: center; gap: .7rem;
  padding: .55rem 0; border-bottom: 1px solid var(--line);
}
.rank-row:last-child { border-bottom: 0; padding-bottom: 0; }
.rank-name { font-size: .94rem; font-weight: 550; line-height: 1.25; color: var(--ink); overflow-wrap: anywhere; }
.rank-track { height: 4px; background: #e4dfd2; overflow: hidden; }
.rank-fill {
  display: block; height: 100%; width: var(--w);
  background: var(--line-strong);
  animation: growBar .7s .08s cubic-bezier(.2,.7,.2,1) both;
}
.rank-pct { font-family: var(--mono); font-size: .74rem; font-weight: 500; color: var(--ink-soft); text-align: right; }

.tags { display: flex; flex-wrap: wrap; gap: .35rem; }
.tag {
  display: inline-block;
  padding: .3rem .46rem;
  border: 1px solid var(--line-strong); border-radius: 2px;
  background: var(--sheet-alt);
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .06em; color: var(--ink-soft);
  line-height: 1.25;
}
.tag.small { padding: .22rem .38rem; font-size: .58rem; }
.followups { display: flex; flex-direction: column; gap: .5rem; margin: 0; padding-left: 1.15rem; }
.followups li { padding-left: .15rem; font-size: .95rem; line-height: 1.5; color: var(--ink-soft); }
.followups li::marker { font-family: var(--mono); font-size: .78rem; color: var(--signal); }

.guide-item { padding: .78rem 0; border-bottom: 1px solid var(--line); }
.guide-item:first-child { padding-top: .2rem; }
.guide-item:last-child { border-bottom: 0; padding-bottom: 0; }
.guide-name {
  display: flex; justify-content: space-between; gap: 1rem;
  margin-bottom: .3rem;
  font-size: .94rem; font-weight: 650; color: var(--ink);
}
.guide-pct { font-family: var(--mono); font-size: .7rem; font-weight: 500; color: var(--muted); }
.guide-text { font-size: .92rem; line-height: 1.52; color: var(--ink-soft); }
.guide-text p { margin: 0 0 .28rem; }
.guide-text p:last-child { margin-bottom: 0; }
.k {
  margin-right: .35rem;
  font-family: var(--mono); font-size: .6rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .07em; color: var(--muted);
}
.fineprint {
  display: flex; gap: .55rem;
  margin-top: 1.15rem; padding-top: .8rem;
  border-top: 1px solid var(--line);
  font-size: .74rem; line-height: 1.5; color: var(--muted);
}
.fineprint b {
  flex: none; margin-top: .1rem;
  font-family: var(--mono); font-size: .62rem; font-weight: 500;
  text-transform: uppercase; letter-spacing: .08em; color: var(--ink-soft);
}

/* Motion */
@keyframes settle {
  from { opacity: 0; transform: translateY(4px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes growBar {
  from { width: 0; }
}

/* Responsive */
@media (max-width: 1024px) {
  .masthead { grid-template-columns: 1fr; gap: 1.8rem; padding: 2.4rem 0 1.9rem; }
  .masthead h1 { font-size: clamp(3rem, 9vw, 4.6rem); max-width: 16ch; }
  .lede { max-width: 44rem; }
  .specs { max-width: 32rem; }
}
@media (max-width: 768px) {
  .block-container { padding: 0 1rem 2.5rem !important; }
  .site-head { flex-direction: column; align-items: flex-start; gap: .65rem; padding: .9rem 0; }
  .head-note { text-align: left; font-size: .6rem; }
  .brand-sub { padding-left: .55rem; }
  .masthead { padding: 1.9rem 0 1.6rem; gap: 1.4rem; }
  .masthead h1 { font-size: clamp(2.55rem, 11.5vw, 3.5rem); line-height: .95; letter-spacing: -.04em; max-width: 12ch; }
  .lede { font-size: .97rem; margin-bottom: 1.2rem; }
  .specs { max-width: none; }
  .st-key-intake_sheet,
  .st-key-readout_sheet {
    padding: 1.1rem 1.05rem 1.1rem !important;
    box-shadow: 3px 3px 0 rgba(20, 24, 22, .06) !important;
  }
  .sheet-title { font-size: 1.35rem; }
  .sheet-head { flex-wrap: wrap; gap: .65rem; }
  .match-name { font-size: 1.45rem; }
  .score-num { font-size: 2rem; }
  .rank-row { grid-template-columns: minmax(0, 1fr) 64px 40px; gap: .5rem; }
  .legend li { grid-template-columns: 88px minmax(0, 1fr); }
  .followups li { font-size: .93rem; }
  .guide-name { flex-direction: column; gap: .15rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation: none !important;
    transition: none !important;
    scroll-behavior: auto !important;
  }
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
            st.session_state[k] = False


# -------------------- Masthead --------------------
st.markdown(
    """
<header class="site-head">
  <div class="brand">
    <span class="brand-mark" aria-hidden="true">
      <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square">
        <path d="M9 2.5v13M2.5 9h13"/>
      </svg>
    </span>
    <span class="brand-name">Disease Detector</span>
    <span class="brand-sub">Triage sheet</span>
  </div>
  <div class="head-note">Demo model · Not a diagnosis</div>
</header>
<section class="masthead">
  <div class="masthead-main">
    <div class="kicker"><span class="kicker-mark" aria-hidden="true"></span>Symptom triage</div>
    <h1>Say it plainly.<br/><span>Get a clear next step.</span></h1>
  </div>
  <div class="masthead-side">
    <p class="lede">Describe how you feel in everyday words. The model pulls out the symptoms it recognises, ranks 20 conditions, flags urgent patterns, and suggests questions worth asking a clinician.</p>
    <dl class="specs">
      <div><dt>Conditions</dt><dd>20</dd></div>
      <div><dt>Symptoms</dt><dd>44</dd></div>
      <div><dt>Ranked matches</dt><dd>5</dd></div>
      <div><dt>Read time</dt><dd>Instant</dd></div>
    </dl>
  </div>
</section>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([0.57, 0.43], gap="large")

# -------------------- Left: intake sheet --------------------
with left:
    with st.container(border=True, key="intake_sheet"):
        st.markdown(
            '<div class="sheet-head">'
            '<div><div class="sheet-kicker">Intake</div>'
            '<h2 class="sheet-title">Describe the symptoms</h2></div>'
            '<span class="status"><span class="status-mark"></span>Ready</span>'
            '</div>'
            '<p class="sheet-help">Use plain words. Include how long it has been going on if you can.</p>',
            unsafe_allow_html=True,
        )

        st.text_area(
            "In your own words",
            key="symptom_text",
            height=168,
            placeholder="For example: I have had a fever, dry cough, and fatigue for two days.",
        )

        st.markdown('<div class="micro-label">Or start from a common pattern</div>', unsafe_allow_html=True)
        examples = [
            ("Fever, cough, sore throat", "I have fever, cough, sore throat and fatigue for 2 days."),
            ("Runny nose, sneezing, itchy eyes", "Runny nose, sneezing, itchy eyes and congestion."),
            ("Chest burning after meals", "Burning chest pain after meals with bloating and nausea."),
            ("Anxious, poor sleep, tense muscles", "I feel anxious, can't sleep, and my muscles are tense."),
        ]
        with st.container(key="quick_rows"):
            for i, (row_label, example_text) in enumerate(examples):
                st.button(
                    row_label,
                    key=f"ex_{i}",
                    use_container_width=True,
                    on_click=_set_symptom_text,
                    args=(example_text,),
                )

        selected_manual = []
        with st.expander("Or select symptoms manually", expanded=False):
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

        st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns([0.62, 0.38], gap="small")
        submitted = c1.button("Run triage →", type="primary", use_container_width=True)
        c2.button("Clear sheet", use_container_width=True, on_click=_clear_all)

        if submitted:
            raw_text = (st.session_state.get("symptom_text") or "").strip()
            found = extract_symptoms(raw_text) if raw_text else set()
            for s in selected_manual:
                if s in SYMPTOMS:
                    found.add(s)

            user_display = raw_text or ("(selected symptoms only)" if selected_manual else "(no symptoms entered)")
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
                    lines.append(f"{i}. **{p['disease']}** ({p['pct']}%) · matched: {match_txt}")
                    lines.append(f"   - {p['advice']} {p['care']}")
                lines.append("")
                lines.append("**Follow-up questions:**")
                for q in fu:
                    lines.append(f"- {q}")
                lines.append("")
                lines.append("_Demo only. Not medical advice or diagnosis. If symptoms are severe or you feel unsafe, seek urgent medical care._")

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
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        with st.expander(f"Intake transcript · {len(st.session_state.messages)} entries", expanded=True):
            for i, msg in enumerate(st.session_state.messages):
                role_label = "You" if msg["role"] == "user" else "Readout"
                st.markdown(f'<div class="msg-head">{role_label}</div>', unsafe_allow_html=True)
                with st.container(key=f"msg_{i}_{msg['role']}"):
                    st.markdown(msg["content"])

# -------------------- Right: readout sheet --------------------
with right:
    with st.container(border=True, key="readout_sheet"):
        res = st.session_state.last_result
        status_html = (
            '<span class="status live"><span class="status-mark"></span>Read complete</span>'
            if res else
            '<span class="status"><span class="status-mark"></span>Awaiting intake</span>'
        )
        st.markdown(
            '<div class="sheet-head">'
            '<div><div class="sheet-kicker">Readout</div>'
            '<h2 class="sheet-title">Triage sheet</h2></div>'
            + status_html + '</div>',
            unsafe_allow_html=True,
        )

        if not res:
            st.markdown(
                '<div class="empty-symbol" aria-hidden="true">+</div>'
                '<div class="empty-title">Nothing to read yet.</div>'
                '<p class="empty-lede">Run the intake and this sheet fills in with four things:</p>'
                '<ul class="legend">'
                '<li><span class="legend-key">Extraction</span><span class="legend-val">Symptoms pulled from plain language</span></li>'
                '<li><span class="legend-key">Ranking</span><span class="legend-val">Five conditions ordered by model confidence</span></li>'
                '<li><span class="legend-key">Triage</span><span class="legend-val">Urgent flags and the safest next step</span></li>'
                '<li><span class="legend-key">Follow-up</span><span class="legend-val">Questions to take to a clinician</span></li>'
                '</ul>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="triage triage-{res["level"]}">'
                f'<div class="triage-meta"><span>Triage</span><span>{res["label"]}</span></div>'
                f'<p class="triage-msg">{res["triage_msg"]}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

            top = res["predictions"][0]
            rank_html = ""
            for p in res["predictions"][1:]:
                rank_html += (
                    '<div class="rank-row">'
                    f'<span class="rank-name">{p["disease"]}</span>'
                    f'<span class="rank-track"><span class="rank-fill" style="--w:{max(3, p["pct"])}%"></span></span>'
                    f'<span class="rank-pct">{p["pct"]}%</span>'
                    '</div>'
                )
            tags_html = "".join(f'<span class="tag">{pretty(s)}</span>' for s in res["found"])
            if not tags_html:
                tags_html = '<span class="legend-val">None recorded</span>'
            follow_html = "".join(f'<li>{q}</li>' for q in res["follow_ups"])

            st.markdown(
                '<div class="read-body">'
                '<div class="read-section">'
                '<div class="section-label">Closest match</div>'
                '<div class="match-top">'
                f'<div class="match-name">{top["disease"]}</div>'
                f'<div class="match-score"><span class="score-num">{top["pct"]}</span><span class="score-unit">%</span></div>'
                '</div>'
                f'<div class="ruler"><div class="ruler-fill" style="--w:{max(3, top["pct"])}%"></div></div>'
                '<div class="ruler-scale"><span>0</span><span>Model confidence</span><span>100</span></div>'
                '<p class="match-note">This is a suggestion from a demo model, not a diagnosis.</p>'
                '</div>'
                '<div class="read-section">'
                '<div class="section-label">Other possibilities</div>'
                f'<div class="rank-list">{rank_html}</div>'
                '</div>'
                '<div class="read-section">'
                f'<div class="section-label">Detected symptoms · {len(res["found"])}</div>'
                f'<div class="tags">{tags_html}</div>'
                '</div>'
                '<div class="read-section">'
                '<div class="section-label">Follow-up questions</div>'
                f'<ol class="followups">{follow_html}</ol>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            with st.expander("Condition guidance", expanded=False):
                guide_html = ""
                for p in res["predictions"][:3]:
                    match_txt = ", ".join(pretty(m) for m in p["matched"]) if p["matched"] else "Limited direct overlap"
                    guide_html += (
                        '<div class="guide-item">'
                        f'<div class="guide-name"><span>{p["disease"]}</span><span class="guide-pct">{p["pct"]}%</span></div>'
                        '<div class="guide-text">'
                        f'<p><span class="k">Matched</span>{match_txt}</p>'
                        f'<p><span class="k">What helps</span>{p["advice"]}</p>'
                        f'<p><span class="k">When to seek care</span>{p["care"]}</p>'
                        '</div>'
                        '</div>'
                    )
                st.markdown(guide_html, unsafe_allow_html=True)

            with st.expander("Matched symptoms by condition", expanded=False):
                rows = ""
                for p in res["predictions"][:5]:
                    inner = "".join(f'<span class="tag small">{pretty(m)}</span>' for m in p["matched"]) or '<span class="legend-val">Limited direct overlap</span>'
                    rows += (
                        '<div class="guide-item">'
                        f'<div class="guide-name"><span>{p["disease"]}</span><span class="guide-pct">{p["pct"]}%</span></div>'
                        f'<div class="tags">{inner}</div>'
                        '</div>'
                    )
                st.markdown(rows, unsafe_allow_html=True)

        st.markdown(
            '<div class="fineprint"><b>Note</b>'
            '<span>Uses a synthetic-data demo model (Random Forest). It can be wrong. '
            'Always consult a qualified healthcare professional for diagnosis or treatment.</span></div>',
            unsafe_allow_html=True,
        )
