import { useNavigate } from "react-router-dom";
import { ShapBars } from "../components/Shap.jsx";
import { Gauge, RiskScale } from "../components/Result.jsx";
import { Disclaimer, PageHead, RiskBadge, pct } from "../components/ui.jsx";
import { useApp } from "../state.jsx";

function Section({ r }) {
  return (
    <div className="card" style={{ marginBottom: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 10 }}>
        <div><h3>{r.prediction}</h3><p className="sub">Model: {r.model} · Dataset: {r.dataset}</p></div>
        <RiskBadge level={r.risk_level} />
      </div>
      <div className="grid g2">
        <div>
          <div className="gauge">
            <Gauge p={r.probability} level={r.risk_level} />
            <dl className="kv">
              <dt>Predicted probability</dt><dd><b>{pct(r.probability)}</b></dd>
              <dt>Risk level</dt><dd>{r.risk_level}</dd>
              <dt>Decision threshold</dt><dd>{pct(r.decision_threshold)} (High ≥ {pct(r.high_risk_threshold)})</dd>
              <dt>Model test ROC-AUC</dt><dd>{r.model_test_roc_auc?.toFixed(3)}</dd>
            </dl>
          </div>
          <RiskScale p={r.probability} t={r.decision_threshold} h={r.high_risk_threshold} />
          {r.warnings.length > 0 ? r.warnings.map((w, i) => <div key={i} className="alert warn"><b>Missing inputs: </b>{w}</div>)
            : <div className="alert info">All inputs were provided.</div>}
          <h4 style={{ margin: "14px 0 6px" }}>Patient input summary</h4>
          <table className="data">
            <tbody>{r.inputs.map((i) => (
              <tr key={i.feature}><td>{i.label}</td><td style={{ color: i.provided ? "inherit" : "var(--mod)" }}>{i.value}</td></tr>))}</tbody>
          </table>
        </div>
        <div>
          <h4 style={{ marginBottom: 6 }}>Most important contributing factors</h4>
          <ol style={{ paddingLeft: 18, margin: "0 0 12px" }}>
            {r.top_factors.map((f) => (
              <li key={f.feature}>{f.label} = <b>{f.value}</b> — {f.direction} the model score ({f.shap > 0 ? "+" : ""}{f.shap.toFixed(3)})</li>))}
          </ol>
          <h4 style={{ marginBottom: 6 }}>SHAP explanation</h4>
          <ShapBars factors={r.shap.factors} limit={15} />
          <p className="sub" style={{ marginTop: 8 }}>{r.shap.note}</p>
          <p className="sub">Population the model was trained on: {r.population_note}</p>
        </div>
      </div>
    </div>
  );
}

export default function RiskReport() {
  const { report } = useApp();
  const nav = useNavigate();
  if (!report) {
    return (
      <>
        <PageHead title="Patient risk report" />
        <div className="card empty">
          <h3>No report yet</h3>
          Run a prediction first. The most recent result is kept here (in this browser) until you run another.
          <div className="actions" style={{ justifyContent: "center" }}>
            <button className="btn" onClick={() => nav("/predict")}>Go to Patient Prediction</button>
            <button className="btn ghost" onClick={() => nav("/multi")}>Multi-disease screening</button>
          </div>
        </div>
      </>
    );
  }
  return (
    <>
      <div className="report-head">
        <div>
          <h2>Patient risk report</h2>
          <div className="sub" style={{ color: "var(--muted)" }}>
            Generated {new Date(report.created).toLocaleString()} · {report.kind === "multi" ? "Multi-disease screening" : "Single prediction"} ·
            {" "}Selected: {report.results.map((r) => r.prediction).join(", ")}
          </div>
        </div>
        <button className="btn no-print" onClick={() => window.print()}>Print / save as PDF</button>
      </div>
      {report.kind === "multi" && (
        <div className="card" style={{ marginBottom: 16 }}>
          <h3>Summary</h3>
          <table className="data">
            <thead><tr><th>Prediction</th><th className="num">Probability</th><th>Risk level</th><th>Top factor</th></tr></thead>
            <tbody>
              {report.results.map((r) => (
                <tr key={r.task}><td>{r.prediction}</td><td className="num">{pct(r.probability)}</td>
                  <td><RiskBadge level={r.risk_level} /></td><td>{r.top_factors[0].label}</td></tr>))}
              {(report.skipped || []).map((r) => (
                <tr key={r.task}><td>{r.prediction}</td><td className="num">—</td><td colSpan={2} style={{ color: "var(--mod)" }}>
                  Not predicted — {(r.errors || []).map((e) => e.label || e.field).join(", ")} {r.status === "insufficient_data" ? "missing" : "invalid"}</td></tr>))}
            </tbody>
          </table>
        </div>
      )}
      {report.results.map((r) => <Section key={r.task} r={r} />)}
      <Disclaimer text={report.results[0]?.disclaimer} />
    </>
  );
}
