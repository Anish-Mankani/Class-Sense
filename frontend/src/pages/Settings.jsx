import { useEffect, useRef, useState } from "react";
import { API } from "../hooks/useClassSense";

const SLIDERS = [
  ["looking_away_seconds", "Looking-away delay", 0.5, 10, 0.5, "s", "How long a head turn must last before it shows as looking away."],
  ["head_down_seconds", "Head-down delay (normal mode)", 1, 60, 1, "s", "Head down with no hand seen: seconds before it counts as head down."],
  ["paper_head_down_seconds", "Head-down delay (paper mode)", 3, 120, 1, "s", "Same rule, but longer, for when students are meant to look down."],
  ["writing_sensitivity", "Writing sensitivity", 0.03, 0.5, 0.01, "", "Lower means smaller hand movements count as writing."],
  ["phone_conf", "Phone confidence", 0.2, 0.95, 0.05, "", "Higher means fewer false phones, but real ones may be missed."],
];

export default function Settings() {
  const [s, setS] = useState(null);
  const [error, setError] = useState("");
  const timer = useRef(null);

  useEffect(() => {
    fetch(`${API}/api/settings`).then((r) => r.json()).then(setS).catch(() => setError("Cannot reach the server. Is it running?"));
  }, []);

  const save = (changes) => {
    setS((prev) => ({ ...prev, ...changes }));
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      fetch(`${API}/api/settings`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) })
        .then((r) => r.json()).then((d) => { setS(d); setError(""); })
        .catch(() => setError("Could not save. Is the server running?"));
    }, 250);
  };

  if (!s) return <div className="rounded-3xl bg-white p-10 text-center text-slate-500 shadow-sm">{error || "Loading settings..."}</div>;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-4xl font-bold">Settings</h1>
        <p className="mt-1 text-lg text-slate-500">Changes apply to the live camera right away and are saved.</p>
      </div>
      {error && <p className="rounded-xl bg-red-50 p-3 text-sm text-red-700">{error}</p>}

      <div className="rounded-3xl bg-white p-6 shadow-sm">
        <h2 className="mb-3 text-xl font-semibold">Mode</h2>
        <div className="flex gap-2" role="group" aria-label="Mode">
          {[["normal", "Normal"], ["paper", "Paper mode"]].map(([key, label]) => (
            <button key={key} onClick={() => save({ mode: key })} aria-pressed={s.mode === key}
              className={`rounded-full px-5 py-2 font-medium ${s.mode === key ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-600"}`}>
              {label}
            </button>
          ))}
        </div>
        <p className="mt-3 text-sm text-slate-500">
          Paper mode waits much longer before marking a head-down student as distracted. Looking away, phones and raised hands are still caught at normal speed.
        </p>
      </div>

      <div className="space-y-6 rounded-3xl bg-white p-6 shadow-sm">
        <h2 className="text-xl font-semibold">Timing and sensitivity</h2>
        {SLIDERS.map(([key, label, min, max, step, unit, help]) => (
          <div key={key}>
            <div className="flex items-center justify-between">
              <label htmlFor={key} className="font-medium">{label}</label>
              <b>{Number(s[key]).toFixed(step < 0.1 ? 2 : 1)}{unit}</b>
            </div>
            <input id={key} type="range" min={min} max={max} step={step} value={s[key]}
              onChange={(e) => save({ [key]: Number(e.target.value) })} className="mt-2 w-full" />
            <p className="text-sm text-slate-500">{help}</p>
          </div>
        ))}
        <label className="flex items-center gap-3 font-medium">
          <input type="checkbox" checked={s.hand_raise_enabled} onChange={(e) => save({ hand_raise_enabled: e.target.checked })} />
          Detect raised hands
        </label>
      </div>
    </div>
  );
}
