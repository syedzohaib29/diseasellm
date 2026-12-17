"""Process disease-symptom dataset and create training data."""

try:
    import pandas as pd
except Exception:  # pragma: no cover - allows importing mapping without pandas
    pd = None

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

# Dataset based on Disease-Symptom Knowledge Database
# Source: https://people.dbmi.columbia.edu/~friedma/Projects/DiseaseSymptomKB/index.html
# and Kaggle datasets

DISEASE_SYMPTOMS = {
    "Common Cold": {
        "common": ["runny_nose", "congestion", "sneezing", "sore_throat", "cough", "fatigue"],
        "occasional": ["fever", "headache", "body_ache"],
        "rare": ["loss_of_smell", "eye_irritation"]
    },
    "Influenza": {
        "common": ["fever", "chills", "fatigue", "body_ache", "headache", "cough"],
        "occasional": ["runny_nose", "sore_throat", "nausea", "loss_of_appetite"],
        "rare": ["vomiting", "diarrhea"]
    },
    "COVID-19": {
        "common": ["fever", "cough", "fatigue", "loss_of_smell", "loss_of_taste"],
        "occasional": ["shortness_of_breath", "body_ache", "headache", "sore_throat"],
        "rare": ["diarrhea", "rash", "confusion"]
    },
    "Pneumonia": {
        "common": ["cough", "fever", "shortness_of_breath", "chest_pain", "fatigue"],
        "occasional": ["confusion", "headache", "muscle_pain", "nausea"],
        "rare": ["joint_pain", "diarrhea"]
    },
    "Tuberculosis": {
        "common": ["cough", "fever", "night_sweats", "weight_loss", "fatigue"],
        "occasional": ["chest_pain", "shortness_of_breath"],
        "rare": ["confusion", "headache"]
    },
    "Bronchial Asthma": {
        "common": ["wheezing", "shortness_of_breath", "chest_pain", "cough"],
        "occasional": ["fatigue", "anxiety"],
        "rare": ["body_ache", "headache"]
    },
    "Hypertension": {
        "common": ["headache", "dizziness", "chest_pain", "anxiety"],
        "occasional": ["fatigue", "confusion"],
        "rare": ["nausea", "vomiting"]
    },
    "Migraine": {
        "common": ["headache", "nausea", "eye_irritation", "dizziness"],
        "occasional": ["fatigue", "anxiety"],
        "rare": ["vomiting", "confusion"]
    },
    "GERD": {
        "common": ["chest_pain", "nausea", "bloating", "abdominal_pain"],
        "occasional": ["cough", "sore_throat"],
        "rare": ["wheezing", "vomiting"]
    },
    "Peptic Ulcer": {
        "common": ["abdominal_pain", "bloating", "nausea", "loss_of_appetite"],
        "occasional": ["vomiting", "weight_loss"],
        "rare": ["chest_pain", "fatigue"]
    },
    "Type 2 Diabetes": {
        "common": ["fatigue", "increased_thirst", "frequent_urination", "weight_loss"],
        "occasional": ["blurred_vision", "slow_healing"],
        "rare": ["headache", "dizziness"]
    },
    "Hypothyroidism": {
        "common": ["fatigue", "weight_gain", "cold_intolerance", "depression"],
        "occasional": ["joint_pain", "muscle_pain"],
        "rare": ["anxiety", "headache"]
    },
    "Major Depression": {
        "common": ["depression", "fatigue", "loss_of_appetite", "anxiety"],
        "occasional": ["weight_loss", "confusion"],
        "rare": ["headache", "body_ache"]
    },
    "Generalized Anxiety": {
        "common": ["anxiety", "fatigue", "muscle_tension", "sleep_problems"],
        "occasional": ["headache", "dizziness"],
        "rare": ["nausea", "chest_pain"]
    },
    "Rheumatoid Arthritis": {
        "common": ["joint_pain", "joint_swelling", "fatigue", "muscle_pain"],
        "occasional": ["fever", "weight_loss"],
        "rare": ["anxiety", "depression"]
    },
    "Chronic Sinusitis": {
        "common": ["congestion", "runny_nose", "facial_pain", "loss_of_smell"],
        "occasional": ["cough", "fatigue"],
        "rare": ["fever", "headache"]
    },
    "Seasonal Allergies": {
        "common": ["sneezing", "runny_nose", "eye_irritation", "congestion"],
        "occasional": ["cough", "fatigue"],
        "rare": ["headache", "sore_throat"]
    },
    "Celiac Disease": {
        "common": ["diarrhea", "abdominal_pain", "bloating", "fatigue"],
        "occasional": ["weight_loss", "nausea"],
        "rare": ["anxiety", "depression"]
    },
    "Irritable Bowel Syndrome": {
        "common": ["abdominal_pain", "bloating", "diarrhea", "constipation"],
        "occasional": ["nausea", "fatigue"],
        "rare": ["anxiety", "depression"]
    },
    "Multiple Sclerosis": {
        "common": ["fatigue", "dizziness", "muscle_weakness", "vision_problems"],
        "occasional": ["muscle_pain", "depression"],
        "rare": ["anxiety", "headache"]
    }
}

# Additional symptoms that can occur in multiple conditions
COMMON_SYMPTOMS = [
    "increased_thirst", "frequent_urination", "blurred_vision", "slow_healing",
    "weight_gain", "cold_intolerance", "depression", "sleep_problems",
    "muscle_tension", "joint_swelling", "facial_pain", "muscle_weakness",
    "vision_problems", "constipation"
]


def create_training_data(num_samples_per_disease=200, random_state=42):
    """Create synthetic training data based on disease-symptom relationships.

    Improvements over the original generator:
    - larger default sample size for more stable training
    - reproducible randomness (random_state)
    - severity-weighted symptom sampling with mild per-sample variation
    - symptom-cluster co-occurrence boosts (realistic presentations)
    - controlled noise (fewer random contradictory symptoms)
    - ensures each sample has at least one symptom
    """

    rng = np.random.default_rng(random_state)

    # Symptom clusters that tend to co-occur in real presentations.
    SYMPTOM_CLUSTERS = [
        {"fever", "chills", "fatigue", "body_ache"},
        {"cough", "sore_throat", "runny_nose", "congestion"},
        {"nausea", "vomiting", "diarrhea", "abdominal_pain"},
        {"anxiety", "depression", "sleep_problems", "muscle_tension"},
        {"joint_pain", "joint_swelling", "muscle_pain", "muscle_weakness"},
        {"shortness_of_breath", "wheezing", "chest_pain", "cough"},
        {"headache", "dizziness", "vision_problems", "confusion"},
    ]

    # Get all unique symptoms
    all_symptoms = set()
    for disease in DISEASE_SYMPTOMS.values():
        for severity in ["common", "occasional", "rare"]:
            all_symptoms.update(disease[severity])
    all_symptoms.update(COMMON_SYMPTOMS)
    all_symptoms = sorted(list(all_symptoms))

    data = []

    for disease, symptoms in DISEASE_SYMPTOMS.items():
        common = [s for s in symptoms["common"] if s in all_symptoms]
        occasional = [s for s in symptoms["occasional"] if s in all_symptoms]
        rare = [s for s in symptoms["rare"] if s in all_symptoms]
        disease_symptoms = set(common + occasional + rare)

        for _ in range(num_samples_per_disease):
            symptom_vector = {s: 0 for s in all_symptoms}

            # Common symptoms: usually present, but not always (70-95%).
            for s in common:
                p = float(rng.uniform(0.70, 0.95))
                if rng.random() < p:
                    symptom_vector[s] = 1

            # Occasional symptoms: moderate chance (20-55%).
            for s in occasional:
                p = float(rng.uniform(0.20, 0.55))
                if rng.random() < p:
                    symptom_vector[s] = 1

            # Rare symptoms: low chance (3-18%).
            for s in rare:
                p = float(rng.uniform(0.03, 0.18))
                if rng.random() < p:
                    symptom_vector[s] = 1

            # Cluster boost: if a sample already shows part of a cluster that is
            # relevant to the disease, increase chance of the rest of that cluster.
            active = {s for s, v in symptom_vector.items() if v == 1}
            for cluster in SYMPTOM_CLUSTERS:
                overlap = len(active.intersection(cluster))
                relevant = cluster.intersection(disease_symptoms)
                if overlap >= 2 and relevant:
                    for s in relevant:
                        if symptom_vector[s] == 0 and rng.random() < 0.25:
                            symptom_vector[s] = 1

            # Small realistic noise: unrelated symptom appears very rarely.
            # Keep this low to avoid destroying class signal.
            for s in all_symptoms:
                if symptom_vector[s] == 0 and s not in disease_symptoms:
                    if rng.random() < 0.003:
                        symptom_vector[s] = 1

            # Ensure at least one symptom is present.
            if sum(symptom_vector.values()) == 0 and common:
                symptom_vector[rng.choice(common)] = 1

            row = {"disease": disease, **symptom_vector}
            data.append(row)

    df = pd.DataFrame(data)
    # Shuffle rows for a cleaner training split.
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df

if __name__ == "__main__":
    # Create a larger, more realistic synthetic dataset.
    df = create_training_data(num_samples_per_disease=200, random_state=42)

    # Save to CSV
    df.to_csv("symptoms_diseases.csv", index=False)
    print(f"Created dataset with {len(df)} samples and {len(df.columns)-1} symptoms")
    print(f"Diseases: {sorted(df.disease.unique())}")