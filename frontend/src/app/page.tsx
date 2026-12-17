"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  fetchSymptoms,
  formatSymptom,
  predictSymptoms,
  type AssistantResponse,
} from "@/lib/api";

const EXAMPLES = [
  "I have fever, cough, sore throat and fatigue for 2 days.",
  "Runny nose, sneezing, itchy eyes and congestion.",
  "Burning chest pain after meals with bloating and nausea.",
  "I feel anxious, can't sleep, and my muscles are tense.",
];

type ChatMessage =
  | { role: "user"; content: string; symptoms: string[] }
  | { role: "assistant"; content: AssistantResponse };

function triageTone(level: string) {
  switch (level) {
    case "urgent":
      return {
        badge: "bg-red-50 text-red-700 ring-red-200",
        panel: "border-red-200 bg-red-50/70",
        dot: "bg-red-500",
        bar: "bg-red-500",
      };
    case "doctor":
      return {
        badge: "bg-amber-50 text-amber-700 ring-amber-200",
        panel: "border-amber-200 bg-amber-50/70",
        dot: "bg-amber-500",
        bar: "bg-amber-500",
      };
    default:
      return {
        badge: "bg-emerald-50 text-emerald-700 ring-emerald-200",
        panel: "border-emerald-200 bg-emerald-50/70",
        dot: "bg-emerald-500",
        bar: "bg-emerald-500",
      };
  }
}

function ConfidenceBar({ value, tone }: { value: number; tone: string }) {
  return (
    <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-slate-100">
      <div
        className={`h-full rounded-full ${tone === "urgent" ? "bg-red-500" : tone === "doctor" ? "bg-amber-500" : "bg-blue-600"}`}
        style={{ width: `${Math.max(4, value)}%` }}
      />
    </div>
  );
}

export default function Home() {
  const [text, setText] = useState("");
  const [groups, setGroups] = useState<Record<string, string[]>>({});
  const [allSymptoms, setAllSymptoms] = useState<string[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadingSymptoms, setLoadingSymptoms] = useState(true);
  const [apiReady, setApiReady] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [showSymptomPicker, setShowSymptomPicker] = useState(false);
  const [activeGroup, setActiveGroup] = useState<string>("All");
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const latestAssistant = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "assistant") return messages[i] as Extract<ChatMessage, { role: "assistant" }>;
    }
    return null;
  }, [messages]);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const data = await fetchSymptoms();
        if (!mounted) return;
        setGroups(data.groups || {});
        setAllSymptoms(data.symptoms || []);
        setApiReady(true);
      } catch {
        if (!mounted) return;
        setApiReady(false);
        setError(
          "Backend not reachable. Start the FastAPI server on http://localhost:8000 and refresh."
        );
      } finally {
        if (mounted) setLoadingSymptoms(false);
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const selectedSet = useMemo(() => new Set(selected), [selected]);

  const visibleSymptoms = useMemo(() => {
    if (activeGroup === "All") return allSymptoms;
    return groups[activeGroup] || [];
  }, [activeGroup, allSymptoms, groups]);

  function toggleSymptom(symptom: string) {
    setSelected((prev) =>
      prev.includes(symptom) ? prev.filter((s) => s !== symptom) : [...prev, symptom]
    );
  }

  function newCheck() {
    setText("");
    setSelected([]);
    setMessages([]);
    setError(null);
  }

  async function onSubmit(e?: React.FormEvent) {
    e?.preventDefault();
    const trimmed = text.trim();
    if (!trimmed && selected.length === 0) return;
    setLoading(true);
    setError(null);

    const userMsg: ChatMessage = { role: "user", content: trimmed, symptoms: [...selected] };
    setMessages((prev) => [...prev, userMsg]);

    try {
      const res = await predictSymptoms({ text: trimmed, selected_symptoms: selected, top_k: 5 });
      setMessages((prev) => [...prev, { role: "assistant", content: res.assistant }]);
      setText("");
    } catch (err: any) {
      setError(err?.message || "Something went wrong while analyzing symptoms.");
    } finally {
      setLoading(false);
    }
  }

  const triage = latestAssistant?.content.triage;
  const tone = triageTone(triage?.level || "self_care");

  return (
    <div className="min-h-screen bg-[#f7f8fa] text-slate-900">
      {/* Top nav */}
      <div className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/85 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-[1600px] items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-sm font-semibold text-white shadow-sm">
              D
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-slate-900">Disease Detector</span>
                <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-slate-500">
                  AI Demo
                </span>
              </div>
              <p className="text-xs text-slate-500">Symptom analysis workspace</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-600 sm:flex">
              <span className={`h-2 w-2 rounded-full ${apiReady === null ? "bg-slate-300" : apiReady ? "bg-emerald-500" : "bg-red-500"}`} />
              {apiReady === null ? "Connecting..." : apiReady ? "API connected" : "API offline"}
            </div>
            <button
              onClick={newCheck}
              className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              New check
            </button>
          </div>
        </div>
      </div>

      <div className="mx-auto grid max-w-[1600px] gap-0 lg:grid-cols-[minmax(0,1fr)_420px] xl:grid-cols-[minmax(0,1fr)_460px]">
        {/* Main / Chat column */}
        <section className="min-h-[calc(100vh-64px)] border-slate-200 lg:border-r">
          <div className="mx-auto flex h-full max-w-4xl flex-col px-4 py-6 sm:px-6">
            {/* Intro */}
            {messages.length === 0 && (
              <div className="mb-6">
                <p className="mb-2 text-xs font-medium uppercase tracking-[0.18em] text-blue-600">Health assistant</p>
                <h1 className="max-w-2xl text-3xl font-semibold tracking-tight text-slate-900 sm:text-4xl">
                  Check symptoms. Understand possibilities.
                </h1>
                <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-600 sm:text-base">
                  Describe what you&apos;re feeling in plain language. The assistant will detect symptoms, suggest
                  possible conditions, and explain what to do next.
                </p>
                <div className="mt-6 grid gap-3 sm:grid-cols-2">
                  {EXAMPLES.map((ex) => (
                    <button
                      key={ex}
                      onClick={() => { setText(ex); setShowSymptomPicker(false); }}
                      className="group rounded-2xl border border-slate-200 bg-white p-4 text-left text-sm text-slate-700 shadow-sm transition hover:border-blue-200 hover:bg-blue-50/40"
                    >
                      <span className="mb-2 block text-[11px] font-medium uppercase tracking-wide text-slate-400 group-hover:text-blue-500">
                        Example
                      </span>
                      {ex}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Messages */}
            <div className="flex-1 space-y-5 pb-6">
              {messages.map((msg, idx) => {
                if (msg.role === "user") {
                  return (
                    <div key={idx} className="flex justify-end">
                      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-blue-600 px-4 py-3 text-sm text-white shadow-sm">
                        <p className="whitespace-pre-wrap leading-6">{msg.content || "(Selected symptoms only)"}</p>
                        {msg.symptoms.length > 0 && (
                          <div className="mt-3 flex flex-wrap gap-1.5">
                            {msg.symptoms.map((s) => (
                              <span key={s} className="rounded-full bg-white/15 px-2 py-0.5 text-[11px] text-blue-50">
                                {formatSymptom(s)}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                }

                const a = msg.content;
                const t = triageTone(a.triage.level);
                return (
                  <div key={idx} className="flex gap-3">
                    <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-xs font-semibold text-white">
                      AI
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="rounded-2xl rounded-tl-md border border-slate-200 bg-white p-5 shadow-sm">
                        <div className="mb-4 flex flex-wrap items-center gap-2">
                          <span className="text-sm font-semibold text-slate-900">Assessment</span>
                          <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium ring-1 ${t.badge}`}>
                            <span className={`h-1.5 w-1.5 rounded-full ${t.dot}`} />
                            {a.triage.label}
                          </span>
                        </div>

                        <div className={`mb-4 rounded-xl border p-3 ${t.panel}`}>
                          <p className="text-sm leading-6 text-slate-700">{a.triage.message}</p>
                        </div>

                        <p className="text-sm leading-6 text-slate-700">{a.summary}</p>

                        {a.detected_symptoms.length > 0 && (
                          <div className="mt-4">
                            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500">Detected symptoms</p>
                            <div className="flex flex-wrap gap-2">
                              {a.detected_symptoms.map((s) => (
                                <span key={s} className="rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-700">
                                  {formatSymptom(s)}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}

                        {a.predictions.length > 0 && (
                          <div className="mt-5 space-y-3">
                            <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Possible conditions</p>
                            {a.predictions.slice(0, 3).map((p, i) => (
                              <div key={p.disease} className="rounded-xl border border-slate-200 bg-slate-50/50 p-4">
                                <div className="flex items-start justify-between gap-4">
                                  <div>
                                    <div className="flex items-center gap-2">
                                      <span className="text-xs text-slate-400">0{i + 1}</span>
                                      <h3 className="text-sm font-semibold text-slate-900">{p.disease}</h3>
                                    </div>
                                    <p className="mt-1 text-xs text-slate-500">
                                      {p.matched_symptoms.length ? `Matched: ${p.matched_symptoms.map(formatSymptom).join(", ")}` : "Limited direct symptom overlap"}
                                    </p>
                                  </div>
                                  <div className="shrink-0 text-right">
                                    <div className="text-sm font-semibold text-slate-900">{p.confidence_pct}%</div>
                                    <div className="text-[10px] uppercase tracking-wide text-slate-400">match</div>
                                  </div>
                                </div>
                                <ConfidenceBar value={p.confidence_pct} tone={a.triage.level} />
                                <p className="mt-3 text-xs leading-5 text-slate-600">{p.advice}</p>
                              </div>
                            ))}
                          </div>
                        )}

                        {a.follow_up_questions.length > 0 && (
                          <div className="mt-5">
                            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500">Follow-up questions</p>
                            <div className="space-y-2">
                              {a.follow_up_questions.map((q) => (
                                <button
                                  key={q}
                                  type="button"
                                  onClick={() => setText((prev) => (prev ? prev + "\n" + q + " " : q + " "))}
                                  className="block w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-left text-xs leading-5 text-slate-700 hover:border-blue-200 hover:bg-blue-50/40"
                                >
                                  {q}
                                </button>
                              ))}
                            </div>
                          </div>
                        )}

                        <p className="mt-5 border-t border-slate-100 pt-4 text-[11px] leading-5 text-slate-500">
                          {a.disclaimer}
                        </p>
                      </div>
                    </div>
                  </div>
                );
              })}

              {loading && (
                <div className="flex gap-3">
                  <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-xs font-semibold text-white">
                    AI
                  </div>
                  <div className="rounded-2xl rounded-tl-md border border-slate-200 bg-white px-4 py-3 shadow-sm">
                    <div className="flex items-center gap-2 text-sm text-slate-500">
                      <span className="inline-flex gap-1">
                        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400 [animation-delay:0ms]" />
                        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400 [animation-delay:150ms]" />
                        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400 [animation-delay:300ms]" />
                      </span>
                      Analyzing symptoms...
                    </div>
                  </div>
                </div>
              )}
              <div ref={chatEndRef} />
            </div>

            {/* Composer */}
            <div className="sticky bottom-0 bg-gradient-to-t from-[#f7f8fa] via-[#f7f8fa] to-transparent pt-4">
              {error && (
                <div className="mb-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
                  {error}
                </div>
              )}

              <div className="rounded-2xl border border-slate-200 bg-white shadow-lg shadow-slate-200/40">
                {showSymptomPicker && (
                  <div className="border-b border-slate-200 p-4">
                    <div className="mb-3 flex items-center justify-between gap-3">
                      <div>
                        <p className="text-sm font-medium text-slate-900">Select symptoms</p>
                        <p className="text-xs text-slate-500">Add symptoms to improve detection accuracy.</p>
                      </div>
                      <span className="text-xs text-slate-500">{selected.length} selected</span>
                    </div>
                    <div className="mb-3 flex flex-wrap gap-2">
                      {["All", ...Object.keys(groups)].map((g) => (
                        <button
                          key={g}
                          type="button"
                          onClick={() => setActiveGroup(g)}
                          className={`rounded-full px-3 py-1.5 text-xs font-medium ${activeGroup === g ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200"}`}
                        >
                          {g}
                        </button>
                      ))}
                    </div>
                    <div className="flex max-h-44 flex-wrap gap-2 overflow-y-auto pr-1">
                      {loadingSymptoms ? (
                        <span className="text-sm text-slate-500">Loading symptoms...</span>
                      ) : (
                        visibleSymptoms.map((symptom) => {
                          const active = selectedSet.has(symptom);
                          return (
                            <button
                              key={symptom}
                              type="button"
                              onClick={() => toggleSymptom(symptom)}
                              className={`rounded-full border px-3 py-1.5 text-xs transition ${active ? "border-blue-200 bg-blue-50 text-blue-700" : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"}`}
                            >
                              {formatSymptom(symptom)}
                            </button>
                          );
                        })
                      )}
                    </div>
                  </div>
                )}

                {selected.length > 0 && (
                  <div className="flex flex-wrap gap-2 border-b border-slate-100 px-4 py-3">
                    {selected.map((s) => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => toggleSymptom(s)}
                        className="inline-flex items-center gap-1 rounded-full bg-blue-50 px-2.5 py-1 text-xs text-blue-700 ring-1 ring-blue-200"
                      >
                        {formatSymptom(s)}
                        <span className="text-blue-400">×</span>
                      </button>
                    ))}
                  </div>
                )}

                <form onSubmit={onSubmit} className="p-3">
                  <textarea
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        onSubmit();
                      }
                    }}
                    placeholder="Describe your symptoms... (e.g. fever, headache, and sore throat for 2 days)"
                    rows={3}
                    className="w-full resize-none rounded-xl border-0 bg-transparent px-2 py-2 text-sm text-slate-900 outline-none placeholder:text-slate-400"
                  />
                  <div className="mt-2 flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setShowSymptomPicker((v) => !v)}
                        className={`rounded-lg border px-3 py-2 text-xs font-medium ${showSymptomPicker ? "border-blue-200 bg-blue-50 text-blue-700" : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"}`}
                      >
                        + Symptoms
                      </button>
                      <span className="hidden text-xs text-slate-400 sm:inline">Enter to send, Shift+Enter for new line</span>
                    </div>
                    <button
                      type="submit"
                      disabled={loading || (!text.trim() && selected.length === 0)}
                      className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {loading ? "Analyzing..." : "Send"}
                      {!loading && (
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" className="opacity-90">
                          <path d="M5 12h14m-6-5 5 5-5 5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      )}
                    </button>
                  </div>
                </form>
              </div>
              <p className="px-1 py-3 text-center text-[11px] text-slate-400">
                Demo only — not medical advice. For emergencies, contact local emergency services.
              </p>
            </div>
          </div>
        </section>

        {/* Right assessment panel */}
        <aside className="hidden border-slate-200 bg-white/60 lg:block">
          <div className="sticky top-16 p-6">
            <div className="mb-5 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">Assessment panel</h2>
              {triage && (
                <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium ring-1 ${tone.badge}`}>
                  <span className={`h-1.5 w-1.5 rounded-full ${tone.dot}`} />
                  {triage.label}
                </span>
              )}
            </div>

            {!latestAssistant ? (
              <div className="space-y-4">
                <div className="rounded-2xl border border-slate-200 bg-white p-5">
                  <p className="text-sm font-medium text-slate-900">Waiting for symptoms</p>
                  <p className="mt-2 text-sm leading-6 text-slate-500">
                    Your assessment summary, top matches, and care guidance will appear here after you submit symptoms.
                  </p>
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white p-5">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">What you get</p>
                  <ul className="mt-3 space-y-3 text-sm text-slate-600">
                    <li className="flex gap-3"><span className="mt-0.5 text-blue-600">●</span>Symptom extraction from natural language</li>
                    <li className="flex gap-3"><span className="mt-0.5 text-blue-600">●</span>Ranked condition suggestions with confidence</li>
                    <li className="flex gap-3"><span className="mt-0.5 text-blue-600">●</span>Red-flag triage and next-step guidance</li>
                    <li className="flex gap-3"><span className="mt-0.5 text-blue-600">●</span>Follow-up questions to refine the result</li>
                  </ul>
                </div>
                <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 text-xs leading-5 text-amber-900">
                  <span className="font-semibold">Safety note:</span> This is a demo tool, not a diagnosis. If you have chest pain, trouble breathing, confusion, or severe symptoms, seek urgent care.
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <div className={`rounded-2xl border p-4 ${tone.panel}`}>
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Triage</p>
                  <p className="mt-2 text-sm leading-6 text-slate-700">{latestAssistant.content.triage.message}</p>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-5">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Top match</p>
                  {latestAssistant.content.predictions[0] ? (
                    <>
                      <div className="mt-3 flex items-end justify-between gap-4">
                        <div>
                          <p className="text-lg font-semibold text-slate-900">{latestAssistant.content.predictions[0].disease}</p>
                          <p className="mt-1 text-xs text-slate-500">Based on reported symptom overlap</p>
                        </div>
                        <p className="text-2xl font-semibold text-slate-900">{latestAssistant.content.predictions[0].confidence_pct}%</p>
                      </div>
                      <ConfidenceBar value={latestAssistant.content.predictions[0].confidence_pct} tone={latestAssistant.content.triage.level} />
                    </>
                  ) : (
                    <p className="mt-2 text-sm text-slate-500">No confident match.</p>
                  )}
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-5">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">All suggestions</p>
                  <div className="mt-3 space-y-3">
                    {latestAssistant.content.predictions.map((p) => (
                      <div key={p.disease}>
                        <div className="flex items-center justify-between gap-3 text-sm">
                          <span className="text-slate-700">{p.disease}</span>
                          <span className="font-medium text-slate-900">{p.confidence_pct}%</span>
                        </div>
                        <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-slate-100">
                          <div className="h-full rounded-full bg-blue-600" style={{ width: `${Math.max(3, p.confidence_pct)}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-5">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Reported symptoms</p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    {latestAssistant.content.detected_symptoms.length ? (
                      latestAssistant.content.detected_symptoms.map((s) => (
                        <span key={s} className="rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-700">
                          {formatSymptom(s)}
                        </span>
                      ))
                    ) : (
                      <span className="text-sm text-slate-500">None detected yet.</span>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
