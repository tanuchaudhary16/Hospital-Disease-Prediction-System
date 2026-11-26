export function PageHead({ title, children }) {
  return (
    <div className="page-head">
      <h2>{title}</h2>
      {children && <p>{children}</p>}
    </div>
  );
}

export function Stat({ label, value, hint }) {
  return (
    <div className="card stat">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}

export function RiskBadge({ level }) {
  return <span className={`badge risk-${level}`}>{level} risk</span>;
}

export function Loading({ text = "Loading…" }) {
  return <div className="loading">{text}</div>;
}

export function ErrorBox({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="alert error">
      <strong>{error.message || String(error)}</strong>
      {error.errors?.length > 0 && (
        <ul>{error.errors.map((e, i) => <li key={i}>{e.label || e.field}: {e.message}</li>)}</ul>
      )}
      {onRetry && <div style={{ marginTop: 8 }}><button className="btn ghost" onClick={onRetry}>Retry</button></div>}
    </div>
  );
}

export function Disclaimer({ text }) {
  return (
    <div className="disclaimer">
      <strong>Medical disclaimer: </strong>
      {text || "This tool produces statistical estimates from models trained on public research datasets. It is not a medical diagnosis and must not be used for clinical decisions."}
    </div>
  );
}

export const pct = (v, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);
export const fix = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));
