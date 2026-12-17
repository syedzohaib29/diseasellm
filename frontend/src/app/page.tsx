"use client";

import { useEffect, useMemo, useState } from "react";
import {
  fetchSymptoms,
  formatSymptom,
  predictSymptoms,
  type AssistantResponse,
} from "@/lib/api";

const EXAMPLES = [
  "I have fever, cough, sore throat and I'm very tired.",
  "Runny nose, sneezing, itchy eyes and congestion for 3 days.",
  "Burning chest pain after meals with bloating and nausea.",
  "I'm feeling anxious, can't sleep, and have muscle tension.",
];

function triageStyles(level: string) {
  switch (level) {
    case "urgent":
      return {
        wrap: "border-red-200 bg-red-50 text-red-900",
        badge: "bg-red-100 text-red-800 border-red-200",
      };
    case "doctor":
      return {
        wrap: "border-amber-200 bg-amber-50 text-amber-950",
        badge: "bg-amber-100 text-amber-800 border-amber-200",
      };
    default:
      return {
        wrap: "border-emerald-200 bg-emerald-50 text-emerald-950",
        badge: "bg-emerald-100 text-emerald-800 border-emerald-200",
      };
  }
}

export default function Home() {
  const [text, setText] = useState("");
  const [groups, setGroups] = useState<Record<string, string[]>>({});
  const [allSymptoms, setAllSymptoms] = useState<string[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadingSymptoms, setLoadingSymptoms] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AssistantResponse | null>(null);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const data = await fetchSymptoms();
        if (!mounted) return;
        setGroups(data.groups || {});
        setAllSymptoms(data.symptoms || []);
      } catch (e) {
        if (!mounted) return;
        setError(
          "Could not load symptoms from the API. Make sure the FastAPI backend is running on http://localhost:8000."
        );
      } finally {
        if (mounted) setLoadingSymptoms(false);
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  const selectedSet = useMemo(() => new Set(selected), [selected]);

  function toggleSymptom(symptom: string) {
    setSelected((prev) =>
      prev.includes(symptom) ? prev.filter((s) => s !== symptom) : [...prev, symptom]
    );
  }

  function clearAll() {
    setText("");
    setSelected([]);
    setResult(null);
    setError(null);
  }

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await predictSymptoms({ text, selected_symptoms: selected, top_k: 5 });
      setResult(res.assistant);
    } catch (err: any) {
      setError(err?.message || "Something went wrong while predicting.");
    } finally {
      setLoading(false);
    }
  }

  const triage = result?.triage;
  const triageStyle = triageStyles(triage?.level || "self_care");

  return (
    <main className="min-h-screen px-4 py-6 md:px-8 md:py-10">
      <div className="mx-auto max-w-7xl">
        <header className="mb-8 flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div className="max-w-3xl">
            <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-teal-200 bg-white/80 px-3 py-1 text-xs font-medium text-teal-800 shadow-sm">
              <span className="h-2 w-2 rounded-full bg-teal-500" />
              AI-assisted health triage demo
            </div>
            <h1 className="text-3xl font-semibold tracking-tight text-slate-900 md:text-5xl">
              Disease Detector
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-600 md:text-base">
              Describe your symptoms in plain language or pick from the list. The model suggests possible
              conditions, shows why they match, and highlights when to seek care.
            </p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white/80 px-4 py-3 text-xs text-slate-600 shadow-sm backdrop-blur">
            <div className="font-medium text-slate-800">Not medical advice</div>
            <div>For demo/education only. Consult a clinician for diagnosis.</div>
          </div>
        </header>

        <div className="grid gap-6 lg:grid-cols-[1.1fr_0.9fr]">
          <section className="rounded-3xl border border-slate-200 bg-white/90 p-5 shadow-card backdrop-blur md:p-6">
            <div className="mb-4 flex items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">Symptom check</h2>
                <p className="text-sm text-slate-500">More detail helps the suggestion quality.</p>
              </div>
              <button
                type="button"
                onClick={clearAll}
                className="rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-600 hover:bg-slate-50"
              >
                Clear
              </button>
            </div>

            <form onSubmit={onSubmit} className="space-y-5">
              <div>
                <label htmlFor="symptoms" className="mb-2 block text-sm font-medium text-slate-700">
                  Describe your symptoms
                </label>
                <textarea
                  id="symptoms"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder="e.g. I've had a fever, dry cough, and fatigue for two days..."
                  className="min-h-[140px] w-full rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-900 outline-none ring-teal-500 placeholder:text-slate-400 focus:ring-2"
                />
                <div className="mt-3 flex flex-wrap gap-2">
                  {EXAMPLES.map((ex) => (
                    <button
                      key={ex}
                      type="button"
                      onClick={() => setText(ex)}
                      className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-600 hover:border-teal-200 hover:bg-teal-50 hover:text-teal-800"
                    >
                      {ex.length > 42 ? ex.slice(0, 42) + "…" : ex}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-3 flex items-center justify-between gap-3">
                  <label className="block text-sm font-medium text-slate-700">
                    Or select symptoms
                  </label>
                  <span className="text-xs text-slate-500">{selected.length} selected</span>
                </div>

                {loadingSymptoms ? (
                  <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-500">
                    Loading symptoms...
                  </div>
                ) : (
                  <div className="space-y-4 rounded-2xl border border-slate-200 bg-slate-50/70 p-4">
                    {Object.entries(groups).map(([group, items]) =>
                      items.length ? (
                        <div key={group}>
                          <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                            {group}
                          </div>
                          <div className="flex flex-wrap gap-2">
                            {items.map((symptom) => {
                              const active = selectedSet.has(symptom);
                              return (
                                <button
                                  key={symptom}
                                  type="button"
                                  onClick={() => toggleSymptom(symptom)}
                                  className={[
                                    "rounded-full border px-3 py-1.5 text-xs transition",
                                    active
                                      ? "border-teal-300 bg-teal-100 text-teal-900"
                                      : "border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50",
                                  ].join(" ")}
                                >
                                  {formatSymptom(symptom)}
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      ) : null
                    )}
                  </div>
                )}
              </div>

              {error && (
                <div className="rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
                  {error}
                </div>
              )}

              <div className="flex items-center gap-3">
                <button
                  type="submit"
                  disabled={loading || (!text.trim() && selected.length === 0)}
                  className="inline-flex items-center justify-center rounded-xl bg-teal-700 px-5 py-3 text-sm font-medium text-white shadow-sm hover:bg-teal-800 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {loading ? "Analyzing symptoms..." : "Analyze symptoms"}
                </button>
                <p className="text-xs text-slate-500">
                  Uses your text + selected symptoms.
                </p>
              </div>
            </form>
          </section>

          <section className="space-y-6">
            <div className="rounded-3xl border border-slate-200 bg-white/90 p-5 shadow-card backdrop-blur md:p-6">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-lg font-semibold text-slate-900">Assistant assessment</h2>
                {result && (
                  <span className={`rounded-full border px-3 py-1 text-xs font-medium ${triageStyle.badge}`}>
                    {result.triage.label}
                  </span>
                )}
              </div>

              {!result ? (
                <div className="rounded-2xl border border-dashed border-slate-200 bg-slate-50 p-6 text-sm text-slate-600">
                  <p className="font-medium text-slate-800">No assessment yet</p>
                  <p className="mt-2 leading-6">
                    Submit your symptoms to see likely conditions, confidence scores, matched symptoms, and
                    recommended next steps.
                  </p>
                  <ul className="mt-4 space-y-2 text-slate-500">
                    <li>• Natural-language symptom extraction</li>
                    <li>• Top condition matches with probabilities</li>
                    <li>• Red-flag triage guidance</li>
                    <li>• Follow-up questions to refine the result</li>
                  </ul>
                </div>
              ) : (
                <div className="space-y-5">
                  <div className={`rounded-2xl border p-4 ${triageStyle.wrap}`}>
                    <div className="text-xs font-semibold uppercase tracking-wide opacity-80">Triage</div>
                    <p className="mt-2 text-sm leading-6">{result.triage.message}</p>
                  </div>

                  <div>
                    <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">Summary</div>
                    <p className="mt-2 text-sm leading-6 text-slate-700">{result.summary}</p>
                  </div>

                  {result.detected_symptoms.length > 0 && (
                    <div>
                      <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                        Detected symptoms
                      </div>
                      <div className="mt-2 flex flex-wrap gap-2">
                        {result.detected_symptoms.map((s) => (
                          <span
                            key={s}
                            className="rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-700"
                          >
                            {formatSymptom(s)}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="space-y-3">
                    <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Possible conditions
                    </div>
                    {result.predictions.length === 0 ? (
                      <p className="text-sm text-slate-500">No predictions yet.</p>
                    ) : (
                      result.predictions.map((p, i) => (
                        <div key={p.disease} className="rounded-2xl border border-slate-200 p-4">
                          <div className="flex items-start justify-between gap-4">
                            <div>
                              <div className="flex items-center gap-2">
                                <span className="text-xs font-medium text-slate-400">#{i + 1}</span>
                                <h3 className="font-semibold text-slate-900">{p.disease}</h3>
                              </div>
                              <p className="mt-1 text-xs text-slate-500">
                                {p.matched_symptoms.length > 0
                                  ? `Matched: ${p.matched_symptoms.map(formatSymptom).join(", ")}`
                                  : "Matched symptoms: limited overlap"}
                              </p>
                            </div>
                            <div className="text-right">
                              <div className="text-sm font-semibold text-slate-900">{p.confidence_pct}%</div>
                              <div className="text-[11px] text-slate-500">confidence</div>
                            </div>
                          </div>
                          <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-100">
                            <div
                              className="h-full rounded-full bg-teal-600"
                              style={{ width: `${Math.max(4, p.confidence_pct)}%` }}
                            />
                          </div>
                          <p className="mt-3 text-sm leading-6 text-slate-600">{p.advice}</p>
                        </div>
                      ))
                    )}
                  </div>

                  {result.follow_up_questions.length > 0 && (
                    <div>
                      <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                        Follow-up questions
                      </div>
                      <ul className="mt-2 space-y-2">
                        {result.follow_up_questions.map((q) => (
                          <li key={q} className="rounded-xl bg-slate-50 px-3 py-2 text-sm text-slate-700">
                            {q}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <p className="border-t border-slate-100 pt-4 text-xs leading-5 text-slate-500">
                    {result.disclaimer}
                  </p>
                </div>
              )}
            </div>
          </section>
        </div>

        <footer className="mt-8 flex flex-col gap-2 border-t border-slate-200/70 pt-5 text-xs text-slate-500 md:flex-row md:items-center md:justify-between">
          <p>
            Built with Next.js + FastAPI + scikit-learn. Model trained on synthetic symptom data for
            demonstration.
          </p>
          <p>API: {process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000"}</p>
        </footer>
      </div>
    </main>
  );
}
