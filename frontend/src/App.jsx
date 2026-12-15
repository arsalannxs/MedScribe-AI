import React, { useState, useEffect } from "react";
import {
  Stethoscope,
  HeartPulse,
  Thermometer,
  Activity,
  FileText,
  Pill,
  Printer,
  Plus,
  Trash2,
  Sparkles,
  Wand2,
  Cpu,
  AlertCircle,
  CornerDownRight,
} from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";

export default function App() {
  const [patients, setPatients] = useState([]);
  const [selectedUhid, setSelectedUhid] = useState(null);

  // Editable Vitals State
  const [vitals, setVitals] = useState({
    bp: "",
    hr: "",
    temp: "",
    spo2: "",
    weight: "",
  });

  // Clinical Notes & Quick Dosage Builder State
  const [activeField, setActiveField] = useState("SYMPTOMS"); // "SYMPTOMS" or "RX"
  const [clinicalNotes, setClinicalNotes] = useState("");
  const [rxInput, setRxInput] = useState("Tab. ");
  const [prescribedMeds, setPrescribedMeds] = useState([]);
  const [followUpAdvice, setFollowUpAdvice] = useState(
    "Drink plenty of warm fluids, take adequate rest, and review after 5 days."
  );

  // ML Prediction & Telemetry State
  const [prediction, setPrediction] = useState({
    section: "SYMPTOMS",
    section_token: "<SEC_SYMPTOMS>",
    top_predictions: [],
    ghost_text: "",
    recommended_rx: [],
    latency_ms: 0,
  });

  useEffect(() => {
    fetch(`${API_BASE}/api/patients`)
      .then((res) => res.json())
      .then((data) => {
        setPatients(data.patients);
        if (data.patients.length > 0) {
          selectPatient(data.patients[0]);
        }
      })
      .catch((err) => console.error("Backend not connected:", err));
  }, []);

  const selectPatient = (patient) => {
    setSelectedUhid(patient.uhid);
    setVitals({ ...patient.vitals });
    setClinicalNotes(patient.starter_note || "");
    setRxInput("Tab. ");
    setPrescribedMeds([]);
    setActiveField("SYMPTOMS");
  };

  const activePatient = patients.find((p) => p.uhid === selectedUhid);
  const currentDraft = activeField === "SYMPTOMS" ? clinicalNotes : rxInput;
  const setCurrentDraft = activeField === "SYMPTOMS" ? setClinicalNotes : setRxInput;

  // Live LSTM Clinical Prediction on every keystroke
  useEffect(() => {
    if (!activePatient) return;

    const controller = new AbortController();
    const timer = setTimeout(() => {
      fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          section: activeField,
          text: currentDraft,
          clinical_context: clinicalNotes,
        }),
      })
        .then((res) => res.json())
        .then((data) => setPrediction(data))
        .catch(() => {});
    }, 45);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [activePatient, activeField, currentDraft, clinicalNotes]);

  const acceptGhostText = () => {
    if (!prediction.ghost_text) return;
    setCurrentDraft((prev) => prev + prediction.ghost_text + " ");
  };

  const insertTokenChip = (tok) => {
    setCurrentDraft((prev) => {
      const trimmed =
        prev.endsWith(" ") || prev.endsWith("\n") || prev === ""
          ? prev
          : prev.replace(/\S+$/, "");
      return trimmed + tok + " ";
    });
  };

  const handleKeyDown = (e) => {
    if (e.key === "Tab" && prediction.ghost_text) {
      e.preventDefault();
      acceptGhostText();
    }
  };

  // Parse completed AI Rx line into structured prescription table
  const handleAddRxLine = () => {
    const line = rxInput.trim();
    if (!line || line === "Tab.") return;

    const freqMatch = line.match(/\b(OD|BID|TID|QID|HS|SOS)\b/i);
    const durMatch = line.match(/for\s+(\d+\s+(?:days?|weeks?))/i);
    const freq = freqMatch ? freqMatch[1].toUpperCase() : "1-0-1 (BID)";
    const duration = durMatch ? durMatch[1] : "5 Days";

    const drugPart = line
      .replace(/\b(OD|BID|TID|QID|HS|SOS)\b.*/i, "")
      .trim();

    setPrescribedMeds((prev) => [
      ...prev,
      {
        drug: drugPart || line,
        dosage: freq,
        timing: line.toLowerCase().includes("before") ? "Before Food" : "After Food",
        duration,
      },
    ]);
    setRxInput("Tab. ");
  };

  const handleAutoPopulateRx = () => {
    if (!prediction.recommended_rx || prediction.recommended_rx.length === 0) return;
    setPrescribedMeds((prev) => {
      const existing = new Set(prev.map((m) => m.drug));
      const fresh = prediction.recommended_rx.filter((m) => !existing.has(m.drug));
      return [...prev, ...fresh];
    });
  };

  const handlePrintPdf = () => {
    window.print();
  };

  return (
    <div className="flex h-screen overflow-hidden bg-slate-100 font-sans">
      {/* LEFT PANEL: PATIENT QUEUE & LIVE VITALS */}
      <aside className="w-80 bg-white border-r border-slate-200 flex flex-col shrink-0">
        {/* Brand Header */}
        <div className="p-4 border-b border-slate-200 flex items-center gap-2.5 bg-teal-950 text-white">
          <div className="w-9 h-9 rounded-xl bg-teal-500/20 border border-teal-400/40 flex items-center justify-center text-teal-300">
            <Stethoscope className="w-5 h-5" />
          </div>
          <div>
            <h1 className="font-bold text-base tracking-tight leading-tight">MedScribe AI</h1>
            <p className="text-[11px] text-teal-300">Doctor EHR &amp; Rx Copilot</p>
          </div>
        </div>

        {/* Outpatient Queue */}
        <div className="px-4 py-2 bg-slate-50 border-b border-slate-200 text-[11px] font-bold uppercase tracking-wider text-slate-500">
          Outpatient Queue ({patients.length})
        </div>
        <div className="max-h-56 overflow-y-auto divide-y divide-slate-100 border-b border-slate-200">
          {patients.map((p) => {
            const isSelected = p.uhid === selectedUhid;
            return (
              <button
                key={p.uhid}
                onClick={() => selectPatient(p)}
                className={`w-full text-left px-4 py-3 transition ${
                  isSelected
                    ? "bg-teal-50/80 border-l-4 border-teal-600"
                    : "hover:bg-slate-50"
                }`}
              >
                <div className="flex justify-between items-center">
                  <span className="font-semibold text-sm text-slate-900">{p.name}</span>
                  <span className="text-[11px] font-mono text-slate-500">
                    {p.age}y / {p.gender[0]}
                  </span>
                </div>
                <p className="text-xs text-teal-700 font-medium truncate mt-0.5">
                  {p.chief_complaint}
                </p>
              </button>
            );
          })}
        </div>

        {/* Editable Patient Vitals */}
        {activePatient && (
          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
                Patient Vitals
              </h2>
              <span className="text-[11px] font-mono bg-slate-100 text-slate-600 px-2 py-0.5 rounded">
                {activePatient.blood_group}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="bg-slate-50 p-2.5 rounded-xl border border-slate-200">
                <label className="text-[10px] font-semibold uppercase text-slate-400 flex items-center gap-1">
                  <HeartPulse className="w-3 h-3 text-rose-500" /> Blood Pressure
                </label>
                <input
                  type="text"
                  value={vitals.bp}
                  onChange={(e) => setVitals({ ...vitals, bp: e.target.value })}
                  className="w-full mt-1 text-xs font-mono font-bold text-slate-800 bg-transparent focus:outline-none"
                />
              </div>

              <div className="bg-slate-50 p-2.5 rounded-xl border border-slate-200">
                <label className="text-[10px] font-semibold uppercase text-slate-400 flex items-center gap-1">
                  <Activity className="w-3 h-3 text-teal-600" /> Heart Rate
                </label>
                <input
                  type="text"
                  value={vitals.hr}
                  onChange={(e) => setVitals({ ...vitals, hr: e.target.value })}
                  className="w-full mt-1 text-xs font-mono font-bold text-slate-800 bg-transparent focus:outline-none"
                />
              </div>

              <div className="bg-slate-50 p-2.5 rounded-xl border border-slate-200">
                <label className="text-[10px] font-semibold uppercase text-slate-400 flex items-center gap-1">
                  <Thermometer className="w-3 h-3 text-amber-500" /> Temperature
                </label>
                <input
                  type="text"
                  value={vitals.temp}
                  onChange={(e) => setVitals({ ...vitals, temp: e.target.value })}
                  className="w-full mt-1 text-xs font-mono font-bold text-slate-800 bg-transparent focus:outline-none"
                />
              </div>

              <div className="bg-slate-50 p-2.5 rounded-xl border border-slate-200">
                <label className="text-[10px] font-semibold uppercase text-slate-400">
                  SpO2 / Weight
                </label>
                <div className="flex gap-1 mt-1 text-xs font-mono font-bold text-slate-800">
                  <span>{vitals.spo2}</span>
                  <span className="text-slate-400">•</span>
                  <span>{vitals.weight}</span>
                </div>
              </div>
            </div>

            {/* Drug Allergy Alert */}
            <div className="bg-amber-50 border border-amber-200 rounded-xl p-3 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
              <div>
                <p className="text-[11px] font-bold text-amber-800 uppercase">Allergy Alert</p>
                <p className="text-xs text-amber-900 mt-0.5">{activePatient.allergies}</p>
              </div>
            </div>
          </div>
        )}
      </aside>

      {/* CENTER PANEL: AI CLINICAL PAD & DOSAGE AUTOCOMPLETE */}
      <main className="flex-1 flex flex-col overflow-y-auto bg-slate-50">
        {/* Top Bar with Live ML Telemetry */}
        <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex items-center justify-between shrink-0">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Clinical Consultation &amp; AI Prescription Pad
            </h2>
            <p className="text-xs text-slate-500">
              Press <kbd className="px-1.5 py-0.5 bg-slate-100 border rounded text-[11px]">Tab ⇥</kbd> to accept LSTM medical term &amp; dosage completions
            </p>
          </div>

          <div className="flex items-center gap-3 bg-slate-900 text-white px-3.5 py-1.5 rounded-xl text-xs font-mono">
            <Cpu className="w-4 h-4 text-teal-400" />
            <span className="text-amber-300">{prediction.section_token}</span>
            <span className="text-slate-600">|</span>
            <span className="text-emerald-400">{prediction.latency_ms} ms</span>
          </div>
        </header>

        <div className="p-6 space-y-5 flex-1">
          {/* 1. CLINICAL SYMPTOMS & DIAGNOSIS PAD */}
          <section
            onClick={() => setActiveField("SYMPTOMS")}
            className={`bg-white rounded-2xl border p-4 shadow-sm transition ${
              activeField === "SYMPTOMS"
                ? "border-teal-500 ring-2 ring-teal-500/15"
                : "border-slate-200"
            }`}
          >
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-teal-800">
                <FileText className="w-4 h-4 text-teal-600" />
                <span>Clinical Notes &amp; Provisional Diagnosis</span>
              </div>
              {prediction.recommended_rx?.length > 0 && (
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    handleAutoPopulateRx();
                  }}
                  className="flex items-center gap-1.5 text-xs font-semibold bg-teal-600 hover:bg-teal-700 text-white px-3 py-1 rounded-lg shadow-sm transition"
                >
                  <Wand2 className="w-3.5 h-3.5" /> Auto-Fill Suggested Rx (
                  {prediction.recommended_rx.length})
                </button>
              )}
            </div>

            {/* Layered Ghost-Text Clinical Editor */}
            <div className="relative w-full h-28 rounded-xl border border-slate-200 bg-slate-50/50 overflow-hidden">
              <div
                aria-hidden="true"
                className="absolute inset-0 p-3 text-sm leading-6 font-sans whitespace-pre-wrap break-words pointer-events-none select-none"
              >
                <span className="text-transparent">{clinicalNotes}</span>
                <span className="text-slate-400">
                  {activeField === "SYMPTOMS" ? prediction.ghost_text : ""}
                </span>
              </div>

              <textarea
                value={clinicalNotes}
                onFocus={() => setActiveField("SYMPTOMS")}
                onChange={(e) => setClinicalNotes(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder={
                  activeField === "SYMPTOMS" && prediction.ghost_text
                    ? ""
                    : "Describe symptoms, examination findings, or provisional diagnosis..."
                }
                className="relative z-10 w-full h-full p-3 text-sm leading-6 font-sans bg-transparent text-slate-900 resize-none focus:outline-none"
              />
            </div>
          </section>

          {/* 2. AI MEDICINE & DOSAGE AUTOCOMPLETE BUILDER */}
          <section
            onClick={() => setActiveField("RX")}
            className={`bg-white rounded-2xl border p-4 shadow-sm transition ${
              activeField === "RX"
                ? "border-teal-500 ring-2 ring-teal-500/15"
                : "border-slate-200"
            }`}
          >
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-teal-800">
                <Pill className="w-4 h-4 text-teal-600" />
                <span>AI Dosage &amp; Medication Composer</span>
              </div>
              <div className="flex items-center gap-1.5">
                {["Tab. Paracetamol ", "Cap. Pantoprazole ", "Tab. Telmisartan "].map(
                  (starter) => (
                    <button
                      key={starter}
                      onClick={(e) => {
                        e.stopPropagation();
                        setActiveField("RX");
                        setRxInput(starter);
                      }}
                      className="text-[11px] bg-slate-100 hover:bg-teal-50 hover:text-teal-700 text-slate-600 px-2 py-0.5 rounded border border-slate-200 transition"
                    >
                      {starter.trim()}
                    </button>
                  )
                )}
              </div>
            </div>

            {/* Layered Ghost-Text Rx Input */}
            <div className="flex gap-2">
              <div className="relative flex-1 h-11 rounded-xl border border-slate-300 bg-white overflow-hidden">
                <div
                  aria-hidden="true"
                  className="absolute inset-0 px-3 py-2.5 text-sm font-mono whitespace-pre overflow-hidden pointer-events-none select-none"
                >
                  <span className="text-transparent">{rxInput}</span>
                  <span className="text-slate-400">
                    {activeField === "RX" ? prediction.ghost_text : ""}
                  </span>
                </div>

                <input
                  type="text"
                  value={rxInput}
                  onFocus={() => setActiveField("RX")}
                  onChange={(e) => setRxInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Tab" && prediction.ghost_text) {
                      e.preventDefault();
                      acceptGhostText();
                    } else if (e.key === "Enter") {
                      e.preventDefault();
                      handleAddRxLine();
                    }
                  }}
                  placeholder={
                    activeField === "RX" && prediction.ghost_text
                      ? ""
                      : "Type medicine name (e.g. Tab. Paracetamol) + Tab for standard dosage..."
                  }
                  className="relative z-10 w-full h-full px-3 py-2.5 text-sm font-mono bg-transparent text-slate-900 focus:outline-none"
                />
              </div>

              <button
                onClick={handleAddRxLine}
                className="flex items-center gap-1.5 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold px-4 rounded-xl transition"
              >
                <Plus className="w-4 h-4" /> Add Rx
              </button>
            </div>

            {/* Top-5 Softmax Medical Token Chips */}
            <div className="mt-3 pt-3 border-t border-slate-100 flex items-center justify-between flex-wrap gap-2">
              <div className="flex items-center gap-1.5 flex-wrap">
                <span className="text-xs text-slate-400 flex items-center gap-1 mr-1">
                  <CornerDownRight className="w-3.5 h-3.5" /> Next Medical Tokens:
                </span>
                {prediction.top_predictions.map((item, i) => (
                  <button
                    key={i}
                    onClick={() => insertTokenChip(item.token)}
                    className="text-xs font-mono px-2.5 py-1 rounded-lg bg-teal-50/70 hover:bg-teal-100 text-teal-900 border border-teal-200/70 transition flex items-center gap-1.5"
                  >
                    <span className="font-semibold">{item.token}</span>
                    <span className="text-[10px] text-teal-600">{item.probability}%</span>
                  </button>
                ))}
              </div>

              {prediction.ghost_text && (
                <button
                  onClick={acceptGhostText}
                  className="text-xs font-semibold text-teal-700 bg-teal-50 hover:bg-teal-100 px-2.5 py-1 rounded-lg border border-teal-200 flex items-center gap-1"
                >
                  <Sparkles className="w-3 h-3" /> Accept Tab ⇥
                </button>
              )}
            </div>
          </section>

          {/* 3. ADVICE / FOLLOW-UP INPUT */}
          <section className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
            <label className="text-xs font-bold uppercase tracking-wider text-slate-500 block mb-1.5">
              Dietary &amp; Follow-Up Instructions
            </label>
            <input
              type="text"
              value={followUpAdvice}
              onChange={(e) => setFollowUpAdvice(e.target.value)}
              className="w-full px-3 py-2 text-xs text-slate-700 border border-slate-200 rounded-xl focus:outline-none focus:border-teal-500"
            />
          </section>
        </div>
      </main>

      {/* RIGHT PANEL: LIVE PRINTABLE PRESCRIPTION PREVIEW */}
      <aside className="w-[430px] bg-slate-200/70 border-l border-slate-300 p-4 flex flex-col shrink-0">
        <div className="flex items-center justify-between mb-3">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
            Live Prescription Preview
          </span>
          <button
            onClick={handlePrintPdf}
            className="flex items-center gap-1.5 bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold px-3.5 py-2 rounded-xl shadow-sm transition"
          >
            <Printer className="w-3.5 h-3.5" /> Print / Save PDF
          </button>
        </div>

        {/* A4 SHEET CONTAINER */}
        <div
          id="printable-prescription"
          className="flex-1 bg-white rounded-xl shadow-md border border-slate-200 p-6 flex flex-col justify-between overflow-y-auto text-slate-900"
        >
          <div>
            {/* Clinic Letterhead */}
            <div className="border-b-2 border-teal-700 pb-3 flex justify-between items-start">
              <div>
                <h3 className="text-base font-extrabold text-teal-900 tracking-tight">
                  MEDSCRIBE CARE CLINIC
                </h3>
                <p className="text-[11px] text-slate-500">
                  AI-Assisted Outpatient Department • Mumbai
                </p>
              </div>
              <div className="text-right text-[11px] text-slate-600">
                <p className="font-bold text-slate-800">Dr. Arsalan Shaikh, MD</p>
                <p>Reg. No: MMC-2026-49102</p>
              </div>
            </div>

            {/* Patient Banner */}
            {activePatient && (
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-2.5 my-3 text-[11px] grid grid-cols-2 gap-y-1">
                <div>
                  <span className="text-slate-400">Patient:</span>{" "}
                  <span className="font-bold text-slate-800">{activePatient.name}</span>
                </div>
                <div className="text-right">
                  <span className="text-slate-400">UHID:</span>{" "}
                  <span className="font-mono font-semibold">{activePatient.uhid}</span>
                </div>
                <div>
                  <span className="text-slate-400">Age/Sex:</span>{" "}
                  <span className="font-semibold">
                    {activePatient.age} Yrs / {activePatient.gender}
                  </span>
                </div>
                <div className="text-right">
                  <span className="text-slate-400">Vitals:</span>{" "}
                  <span className="font-mono">
                    BP {vitals.bp} | Temp {vitals.temp}
                  </span>
                </div>
              </div>
            )}

            {/* Clinical Summary */}
            <div className="mb-4">
              <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
                Clinical Findings &amp; Diagnosis
              </p>
              <p className="text-xs text-slate-700 leading-relaxed bg-slate-50/70 p-2 rounded border border-slate-100 min-h-[44px]">
                {clinicalNotes.trim() || "No clinical notes entered yet."}
              </p>
            </div>

            {/* Rx Symbol + Structured Medications Table */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-lg font-serif font-extrabold text-teal-800">℞</span>
                <span className="text-[10px] text-slate-400 uppercase font-semibold">
                  Prescribed Medications ({prescribedMeds.length})
                </span>
              </div>

              {prescribedMeds.length > 0 ? (
                <table className="w-full text-left border-collapse text-[11px]">
                  <thead>
                    <tr className="border-b border-slate-300 text-slate-500">
                      <th className="py-1.5">Medicine</th>
                      <th className="py-1.5">Dosage</th>
                      <th className="py-1.5">Duration</th>
                      <th className="py-1.5 w-6 print:hidden"></th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {prescribedMeds.map((med, idx) => (
                      <tr key={idx}>
                        <td className="py-2 pr-1">
                          <p className="font-bold text-slate-800">{med.drug}</p>
                          <p className="text-[10px] text-slate-500">{med.timing}</p>
                        </td>
                        <td className="py-2 font-mono font-semibold text-teal-800">
                          {med.dosage}
                        </td>
                        <td className="py-2 text-slate-600">{med.duration}</td>
                        <td className="py-2 text-right print:hidden">
                          <button
                            onClick={() =>
                              setPrescribedMeds((prev) => prev.filter((_, i) => i !== idx))
                            }
                            className="text-slate-400 hover:text-rose-600"
                            title="Remove medicine"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div className="border border-dashed border-slate-200 rounded-lg p-4 text-center text-xs text-slate-400">
                  Type a medicine in the composer or click <strong>Auto-Fill Suggested Rx</strong> to add medications.
                </div>
              )}
            </div>
          </div>

          {/* Footer Advice & Signature */}
          <div className="pt-4 mt-4 border-t border-slate-200 space-y-4">
            <div>
              <p className="text-[10px] font-bold uppercase text-slate-400">Advice</p>
              <p className="text-[11px] text-slate-700 mt-0.5">{followUpAdvice}</p>
            </div>

            <div className="flex justify-between items-end pt-2">
              <p className="text-[9px] text-slate-400 max-w-[200px]">
                Clinical Decision Support Prototype — For Academic &amp; Educational Demonstration Only.
              </p>
              <div className="text-right">
                <div className="w-28 border-b border-slate-400 mb-1 ml-auto"></div>
                <p className="text-[10px] font-bold text-slate-700">Authorized Signature</p>
              </div>
            </div>
          </div>
        </div>
      </aside>
    </div>
  );
}