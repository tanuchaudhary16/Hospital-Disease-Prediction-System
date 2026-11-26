import { useNavigate } from "react-router-dom";
import { ShapBars } from "./Shap.jsx";
import { Disclaimer, RiskBadge, pct } from "./ui.jsx";

const COLORS = { Low: "#15803d", Moderate: "#b45309", High: "#b91c1c" };

export function Gauge({ p, level }) {
  const r = 50, c = 2 * Math.PI * r;
  return (
    <svg className="gauge-ring" viewBox="0 0 120 120" role="img" aria-label={`Probability ${pct(p)}`}>
      <circle cx="60" cy="60" r={r} fill="none" stroke="#e2e8f0" strokeWidth="12" />
      <circle cx="60" cy="60" r={r} fill="none" stroke={COLORS[level]} strokeWidth="12" strokeLinecap="round"
        strokeDasharray={`${c * p} ${c}`} transform="rotate(-90 60 60)" />
      <text x="60" y="66" textAnchor="middle" fontSize="20" fontWeight="800" fill="#0f172a">{pct(p, 0)}</text>
    </svg>
  );
}

export function RiskScale({ p, t, h }) {
  return (
    <div>
      <div className="scale" style={{ "--t": `${t * 100}%`, "--h": `${h * 100}%` }}>
        <div className="marker" style={{ left: `${p * 100}%` }} />
      </div>
      <div className="scale-labels">
        <span>0%</span><span>Decision threshold {pct(t)}</span><span>High {pct(h)}</span><span>100%</span>
      </div>
    </div>
  );
}

export default function ResultPanel({ result }) {
  const nav = useNavigate();
  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", gap: 10, alignItems: "flex-start" }}>
        <div>
          <h3>{result.prediction}</h3>
          <p className="sub">{result.model}</p>
        </div>
        <RiskBadge level={result.risk_level} />
      </div>
      <div className="gauge">
        <Gauge p={result.probability} level={result.risk_level} />
        <div>
          <div className="prob">{pct(result.probability)}</div>
          <div style={{ color: "var(--muted)", fontSize: 12.5 }}>Estimated probability (calibrated model output)</div>
          <div style={{ fontSize: 12.5, marginTop: 6 }}>
            {result.flagged ? "Above" : "Below"} the model's decision threshold of {pct(result.decision_threshold)}.
          </div>
        </div>
      </div>
      <RiskScale p={result.probability} t={result.decision_threshold} h={result.high_risk_threshold} />
      {result.warnings.map((w, i) => <div key={i} className="alert warn">{w}</div>)}
      <h3 style={{ marginTop: 16 }}>Top contributing factors (SHAP)</h3>
      <ShapBars factors={result.shap.factors} limit={8} />
      <p className="sub" style={{ marginTop: 8 }}>{result.shap.note}</p>
      <div className="actions no-print">
        <button className="btn" onClick={() => nav("/report")}>Open Patient Risk Report</button>
        <button className="btn ghost" onClick={() => nav("/explainability")}>Full SHAP explanation</button>
      </div>
      <Disclaimer text={result.disclaimer} />
    </div>
  );
}
