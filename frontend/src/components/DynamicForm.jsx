import { useMemo, useState } from "react";

export function validateClient(features, values) {
  const errs = {};
  for (const f of features) {
    const v = values[f.name];
    const blank = v === undefined || v === null || v === "";
    if (blank) {
      if (f.required) errs[f.name] = "Required";
      continue;
    }
    if (f.type === "number") {
      const x = Number(v);
      if (!Number.isFinite(x)) errs[f.name] = "Must be a number";
      else if (x < f.min || x > f.max) errs[f.name] = `Allowed range ${f.min}–${f.max}${f.unit ? " " + f.unit : ""}`;
    }
  }
  return errs;
}

export function toPayload(features, values) {
  const out = {};
  for (const f of features) {
    const v = values[f.name];
    if (v === undefined || v === "") continue;
    out[f.name] = f.type === "number" ? Number(v) : v;
  }
  return out;
}

export function Field({ f, value, onChange, error, disabledNote }) {
  return (
    <div className={`field ${error ? "has-error" : ""}`}>
      <label htmlFor={`f-${f.name}`}>
        {f.label}
        {f.unit && f.type === "number" ? ` (${f.unit})` : ""}
        {f.required ? <span className="req">*</span> : <span className="opt">optional</span>}
      </label>
      {f.type === "number" ? (
        <input id={`f-${f.name}`} type="number" inputMode="decimal" min={f.min} max={f.max} step={f.step || "any"}
          placeholder={`${f.min} – ${f.max}`} value={value ?? ""} onChange={(e) => onChange(f.name, e.target.value)} />
      ) : (
        <select id={`f-${f.name}`} value={value ?? ""} onChange={(e) => onChange(f.name, e.target.value)}>
          <option value="">{f.required ? "Select…" : "Not known"}</option>
          {f.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
      )}
      {error ? <div className="err">{error}</div> : (f.help || disabledNote) && <div className="help">{disabledNote || f.help}</div>}
    </div>
  );
}

export default function DynamicForm({ task, onSubmit, busy, example }) {
  const [values, setValues] = useState({});
  const [errors, setErrors] = useState({});
  const required = useMemo(() => task.features.filter((f) => f.required), [task]);
  const optional = useMemo(() => task.features.filter((f) => !f.required), [task]);

  const change = (name, v) => {
    setValues((s) => ({ ...s, [name]: v }));
    setErrors((s) => ({ ...s, [name]: undefined }));
  };
  const submit = (e) => {
    e.preventDefault();
    const errs = validateClient(task.features, values);
    setErrors(errs);
    if (Object.keys(errs).length === 0) onSubmit(toPayload(task.features, values));
  };

  return (
    <form onSubmit={submit} noValidate>
      <div className="form-grid">
        <div className="fieldset-title">Required inputs</div>
        {required.map((f) => <Field key={f.name} f={f} value={values[f.name]} onChange={change} error={errors[f.name]} />)}
        {optional.length > 0 && <div className="fieldset-title">Optional inputs (imputed if left empty — reported as a warning)</div>}
        {optional.map((f) => <Field key={f.name} f={f} value={values[f.name]} onChange={change} error={errors[f.name]} />)}
      </div>
      {Object.values(errors).some(Boolean) && <div className="alert error">Please correct the highlighted fields.</div>}
      <div className="actions">
        <button className="btn" type="submit" disabled={busy}>{busy ? "Running model…" : "Estimate risk"}</button>
        {example && <button type="button" className="btn ghost" onClick={() => { setValues(example); setErrors({}); }}>Fill example record</button>}
        <button type="button" className="btn ghost" onClick={() => { setValues({}); setErrors({}); }}>Clear</button>
      </div>
    </form>
  );
}
