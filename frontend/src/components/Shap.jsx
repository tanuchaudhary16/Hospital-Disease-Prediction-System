export function ShapBars({ factors, limit = 12 }) {
  const rows = factors.slice(0, limit);
  const max = Math.max(...rows.map((r) => Math.abs(r.shap ?? r.mean_abs_shap ?? 0)), 1e-6);
  return (
    <div>
      <div className="legend">
        <span><i style={{ background: "var(--pos)" }} />Pushes model score up</span>
        <span><i style={{ background: "var(--neg)" }} />Pushes model score down</span>
      </div>
      {rows.map((r) => {
        const w = (Math.abs(r.shap) / max) * 50;
        return (
          <div className="shap-row" key={r.feature}>
            <div className="name" title={r.label}>{r.label}<small>{r.value}</small></div>
            <div className="shap-track"><div className="axis" />
              <div className={`shap-bar ${r.shap >= 0 ? "pos" : "neg"}`} style={{ width: `${w}%` }} />
            </div>
            <div className="shap-val">{r.shap > 0 ? "+" : ""}{r.shap.toFixed(3)}</div>
          </div>
        );
      })}
    </div>
  );
}

export function GlobalShapBars({ items, limit = 12 }) {
  const rows = items.slice(0, limit);
  const max = Math.max(...rows.map((r) => r.mean_abs_shap), 1e-6);
  return rows.map((r) => (
    <div className="shap-row" key={r.feature} style={{ gridTemplateColumns: "minmax(150px,1.2fr) 2fr 64px" }}>
      <div className="name" title={r.label}>{r.label}</div>
      <div className="shap-track">
        <div className="shap-bar" style={{ left: 0, width: `${(r.mean_abs_shap / max) * 100}%`, background: "var(--primary)" }} />
      </div>
      <div className="shap-val">{r.mean_abs_shap.toFixed(3)}</div>
    </div>
  ));
}
