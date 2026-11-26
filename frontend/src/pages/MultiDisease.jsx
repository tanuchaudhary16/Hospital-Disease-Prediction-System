import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api.js";
import { Field, toPayload, validateClient } from "../components/DynamicForm.jsx";
import { Disclaimer, ErrorBox, Loading, PageHead, RiskBadge, pct } from "../components/ui.jsx";
import { useApp } from "../state.jsx";

export default function MultiDisease() {
  const { spec, setReport } = useApp();
  const nav = useNavigate();
  const [selected, setSelected] = useState(["diabetes", "heart", "ckd", "copd", "stroke"]);
  const [common, setCommon] = useState({});
  const [specific, setSpecific] = useState({});
  const [errors, setErrors] = useState({});
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState(null);
  const [error, setError] = useState(null);
  if (!spec) return <Loading />;

  const tasks = spec.tasks.filter((t) => spec.disease_keys.includes(t.key));
  const commonOf = (task, field) => !!tasks.find((x) => x.key === task)?.features.find((f) => f.name === field)?.common;
  const toggle = (k) => setSelected((s) => (s.includes(k) ? s.filter((x) => x !== k) : [...s, k]));
  const setSpec = (task) => (name, v) => setSpecific((s) => ({ ...s, [task]: { ...(s[task] || {}), [name]: v } }));

  const run = async () => {
    const errs = validateClient(spec.common_fields, common);
    setErrors(errs);
    if (Object.keys(errs).length || selected.length === 0) return;
    setBusy(true); setError(null);
    try {
      const sp = {};
      for (const k of selected) {
        const t = tasks.find((x) => x.key === k);
        sp[k] = toPayload(t.features.filter((f) => !f.common), specific[k] || {});
      }
      const r = await api.predictMulti({ diseases: selected, common: toPayload(spec.common_fields, common), specific: sp });
      setRes(r);
      const ok = r.results.filter((x) => x.status === "ok");
      if (ok.length) setReport({ kind: "multi", created: new Date().toISOString(), results: ok, skipped: r.results.filter((x) => x.status !== "ok") });
    } catch (e) { setError(e); } finally { setBusy(false); }
  };

  return (
    <>
      <PageHead title="Multi-disease risk screening">
        Enter a shared patient profile once, add the disease-specific measurements, and run several independent models together.
        A disease is only predicted when all of its required inputs are present — otherwise it is reported as "insufficient data".
      </PageHead>
      <div className="card" style={{ marginBottom: 16 }}>
        <h3>1. Select diseases</h3>
        <div className="check-row" style={{ marginTop: 10 }}>
          {tasks.map((t) => (
            <label key={t.key} className={`check ${selected.includes(t.key) ? "on" : ""}`}>
              <input type="checkbox" checked={selected.includes(t.key)} onChange={() => toggle(t.key)} />{t.name}
            </label>
          ))}
        </div>
      </div>
      <div className="card" style={{ marginBottom: 16 }}>
        <h3>2. Shared patient profile</h3>
        <p className="sub">Mapped automatically to each model's own encoding (e.g. age → BRFSS age group for COPD).</p>
        <div className="form-grid">
          {spec.common_fields.map((f) => (
            <Field key={f.name} f={f} value={common[f.name]} error={errors[f.name]}
              onChange={(n, v) => { setCommon((s) => ({ ...s, [n]: v })); setErrors((e) => ({ ...e, [n]: undefined })); }} />
          ))}
        </div>
      </div>
      {selected.map((k) => {
        const t = tasks.find((x) => x.key === k);
        const own = t.features.filter((f) => !f.common);
        return (
          <details key={k} className="acc" open>
            <summary>3. {t.name} — disease-specific inputs <span className="chip">{own.filter((f) => f.required).length} required</span></summary>
            <div className="body">
              <p className="sub">{t.population_note}</p>
              <div className="form-grid">
                {own.map((f) => <Field key={f.name} f={f} value={specific[k]?.[f.name]} onChange={setSpec(k)} />)}
              </div>
            </div>
          </details>
        );
      })}
      <div className="actions">
        <button className="btn" onClick={run} disabled={busy || selected.length === 0}>{busy ? "Running models…" : `Run ${selected.length} model(s)`}</button>
        {Object.values(errors).some(Boolean) && <span className="err" style={{ color: "var(--high)" }}>Complete the required profile fields.</span>}
      </div>
      <ErrorBox error={error} />
      {res && (
        <>
          <h3 style={{ margin: "22px 0 10px" }}>Results</h3>
          <div className="multi-grid">
            {res.results.map((r) => (
              <div key={r.task} className="card result-tile">
                <h4>{r.prediction}{r.status === "ok" && <RiskBadge level={r.risk_level} />}</h4>
                {r.status === "ok" ? (
                  <>
                    <div className="p">{pct(r.probability)}</div>
                    <div className="sub">Threshold {pct(r.decision_threshold)} · test ROC-AUC {r.model_test_roc_auc?.toFixed(3)}</div>
                    <div style={{ fontSize: 12.5 }}>Top factor: <b>{r.top_factors[0].label}</b> ({r.top_factors[0].shap > 0 ? "↑" : "↓"})</div>
                    {r.warnings.length > 0 && <div className="alert warn" style={{ fontSize: 12 }}>Some optional inputs were imputed.</div>}
                  </>
                ) : (
                  <div className="alert warn" style={{ fontSize: 12.5 }}>
                    <b>{r.message}</b>
                    <ul>{(r.errors || []).map((e) => <li key={e.field}>{e.label || e.field}: {e.message}{commonOf(r.task, e.field) ? " (set it in the shared profile)" : ""}</li>)}</ul>
                  </div>
                )}
              </div>
            ))}
          </div>
          {res.results.some((r) => r.status === "ok") && <div className="actions"><button className="btn" onClick={() => nav("/report")}>Open Patient Risk Report</button></div>}
          <Disclaimer text={res.disclaimer} />
        </>
      )}
    </>
  );
}
