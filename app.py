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
.stApp { background: #f7f8fa; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px; }
[data-testid="stHeader"] { background: rgba(247,248,250,0.85); backdrop-filter: blur(8px); }
.hero-title { font-size: 2rem; font-weight: 700; color: #0f172a; letter-spacing: -0.02em; margin-bottom: 0.25rem; }
.hero-sub { color: #475569; font-size: 0.98rem; line-height: 1.6; margin-bottom: 0.25rem; }
.badge { display:inline-block; padding: 0.25rem 0.6rem; border-radius: 999px; font-size: 0.72rem; font-weight: 600; background:#eef2ff; color:#3730a3; border:1px solid #c7d2fe; }
.card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px; padding: 1rem 1rem; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }
.card-title { font-size: 0.78rem; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 0.6rem; }
.muted { color:#64748b; font-size:0.9rem; line-height:1.6; }
.triage-urgent { background:#fef2f2; border:1px solid #fecaca; color:#991b1b; padding:0.9rem 1rem; border-radius:12px; }
.triage-doctor { background:#fffbeb; border:1px solid #fde68a; color:#92400e; padding:0.9rem 1rem; border-radius:12px; }
.triage-self_care { background:#ecfdf5; border:1px solid #a7f3d0; color:#065f46; padding:0.9rem 1rem; border-radius:12px; }
.pill { display:inline-block; padding:0.28rem 0.65rem; margin:0 0.35rem 0.35rem 0; border-radius:999px; background:#f1f5f9; color:#334155; font-size:0.76rem; border:1px solid #e2e8f0; }
.small-note { color:#64748b; font-size:0.76rem; line-height:1.6; }
div.stButton > button { border-radius: 10px; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)

# Header
h1, h2 = st.columns([0.72, 0.28])
with h1:
    st.markdown('<span class="badge">AI-ASSISTED HEALTH TRIAGE DEMO</span>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Disease Detector</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Describe your symptoms in plain language. Get possible condition matches, triage guidance, and next-step questions.</div>',
        unsafe_allow_html=True,
    )
with h2:
    st.markdown(
        '<div class="card"><div class="card-title">Safety</div><div class="muted">Demo only — not medical advice. For severe symptoms or emergencies, seek urgent care.</div></div>',
        unsafe_allow_html=True,
    )

left, right = st.columns([0.62, 0.38], gap="large")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Symptom check</div>', unsafe_allow_html=True)

    examples = [
        "I have fever, cough, sore throat and fatigue for 2 days.",
        "Runny nose, sneezing, itchy eyes and congestion.",
        "Burning chest pain after meals with bloating and nausea.",
        "I feel anxious, can't sleep, and my muscles are tense.",
    ]
    ex_cols = st.columns(2)
    for i, ex in enumerate(examples):
        if ex_cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state["prefill_text"] = ex

    user_text = st.text_area(
        "Describe your symptoms",
        value=st.session_state.get("prefill_text", ""),
        height=140,
        placeholder="e.g. I've had a fever, dry cough, and fatigue for two days...",
        label_visibility="collapsed",
    )

    with st.expander("Select symptoms manually (optional)", expanded=False):
        groups = {
            "General": ["fever", "chills", "fatigue", "night_sweats", "weight_loss", "weight_gain"],
            "Respiratory": ["cough", "sore_throat", "runny_nose", "congestion", "sneezing", "shortness_of_breath", "wheezing", "loss_of_smell", "loss_of_taste"],
            "Pain / Neuro": ["headache", "body_ache", "muscle_pain", "muscle_weakness", "muscle_tension", "joint_pain", "joint_swelling", "chest_pain", "facial_pain", "dizziness", "confusion", "vision_problems", "blurred_vision"],
            "Digestive": ["nausea", "vomiting", "diarrhea", "abdominal_pain", "bloating", "constipation", "loss_of_appetite"],
            "Mental / Sleep": ["anxiety", "depression", "sleep_problems"],
            "Other": ["eye_irritation", "increased_thirst", "frequent_urination", "slow_healing", "cold_intolerance", "rash"],
        }
        selected_manual = []
        for gname, items in groups.items():
            st.caption(gname)
            cols = st.columns(3)
            for i, s in enumerate(items):
                if s in SYMPTOMS and cols[i % 3].checkbox(pretty(s), key=f"sym_{s}"):
                    selected_manual.append(s)

    c1, c2, _ = st.columns([0.22, 0.18, 0.6])
    submitted = c1.button("Analyze symptoms", type="primary", use_container_width=True)
    clear = c2.button("Clear", use_container_width=True)

    if clear:
        st.session_state.messages = []
        st.session_state.last_result = None
        st.session_state["prefill_text"] = ""
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # Chat/history
    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
    if st.session_state.messages:
        st.markdown('<div class="card"><div class="card-title">Conversation</div>', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        found = extract_symptoms(user_text) if user_text.strip() else set()
        for s in (selected_manual if "selected_manual" in locals() else []):
            if s in SYMPTOMS:
                found.add(s)

        user_display = user_text.strip() or "(selected symptoms only)"
        if found:
            user_display += "\n\n**Selected/detected symptoms:** " + ", ".join(pretty(s) for s in sorted(found))
        st.session_state.messages.append({"role": "user", "content": user_display})

        if not found:
            assistant_text = "I couldn't detect recognizable symptoms. Try describing what you're feeling (for example: *fever, sore throat, and fatigue for 2 days*) or select symptoms manually."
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
                advice, care = DISEASE_GUIDANCE.get(disease, ("Monitor symptoms and rest/hydrate as appropriate.", "See a clinician if symptoms are severe, persistent, or worsening."))
                predictions.append({
                    "disease": disease,
                    "prob": prob,
                    "pct": int(round(prob * 100)),
                    "matched": matched,
                    "advice": advice,
                    "care": care,
                })

            summary = f"Based on your symptoms (**{', '.join(pretty(s) for s in sorted(found))}**), the closest match is **{predictions[0]['disease']}** ({predictions[0]['pct']}% model confidence). This is a decision-support suggestion, not a medical diagnosis."
            fu = follow_ups(found, top_label)

            # Build assistant markdown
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

with right:
    res = st.session_state.last_result
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Assessment panel</div>', unsafe_allow_html=True)

    if not res:
        st.markdown('<div class="muted">Your assessment summary, top matches, and care guidance will appear here after you submit symptoms.</div>', unsafe_allow_html=True)
        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
        st.markdown(
            """
<div class="muted">
<b>What you get</b><br/>
• Symptom extraction from plain language<br/>
• Ranked condition suggestions with confidence<br/>
• Red-flag triage and next-step guidance<br/>
• Follow-up questions to refine the result
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="triage-{res["level"]}"><b>{res["label"]}</b><br/><span style="font-size:0.9rem;line-height:1.6">{res["triage_msg"]}</span></div>', unsafe_allow_html=True)
        st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

        st.markdown('<div class="card-title">Top match</div>', unsafe_allow_html=True)
        top = res["predictions"][0]
        st.markdown(f"**{top['disease']}**")
        st.progress(max(0.03, top["prob"]))
        st.caption(f"{top['pct']}% model confidence")

        st.markdown('<div class="card-title">All suggestions</div>', unsafe_allow_html=True)
        for p in res["predictions"]:
            st.write(f"**{p['disease']}** — {p['pct']}%")
            st.progress(max(0.03, p["prob"]))

        st.markdown('<div class="card-title">Detected symptoms</div>', unsafe_allow_html=True)
        pills = "".join([f'<span class="pill">{pretty(s)}</span>' for s in res["found"]]) or '<span class="muted">None</span>'
        st.markdown(pills, unsafe_allow_html=True)

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">Follow-up questions</div>', unsafe_allow_html=True)
        for q in res["follow_ups"]:
            st.markdown(f"- {q}")

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="small-note">This tool uses a synthetic-data demo model (RandomForest). It can be wrong. Always consult a qualified healthcare professional for diagnosis or treatment.</div>', unsafe_allow_html=True)
