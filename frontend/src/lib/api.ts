export type Prediction = {
  disease: string;
  probability: number;
  confidence_pct: number;
  matched_symptoms: string[];
  typical_symptoms: string[];
  advice: string;
};

export type Triage = {
  level: "self_care" | "doctor" | "urgent" | string;
  label: string;
  message: string;
};

export type AssistantResponse = {
  summary: string;
  triage: Triage;
  detected_symptoms: string[];
  predictions: Prediction[];
  follow_up_questions: string[];
  disclaimer: string;
};

export type PredictResponse = {
  ok: boolean;
  assistant: AssistantResponse;
};

export type SymptomsResponse = {
  symptoms: string[];
  groups: Record<string, string[]>;
};

// Default to same-origin (works when FastAPI serves the built frontend).
// For local Next.js dev, set NEXT_PUBLIC_API_BASE=http://localhost:8000
const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "";

export async function fetchSymptoms(): Promise<SymptomsResponse> {
  const res = await fetch(`${API_BASE}/api/symptoms`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to load symptoms");
  return res.json();
}

export async function predictSymptoms(payload: {
  text: string;
  selected_symptoms: string[];
  top_k?: number;
}): Promise<PredictResponse> {
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ top_k: 5, ...payload }),
  });
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(msg || "Prediction request failed");
  }
  return res.json();
}

export function formatSymptom(s: string): string {
  return s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}
