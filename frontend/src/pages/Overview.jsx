import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Bar, BarChart, Legend, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api.js";
import { Disclaimer, ErrorBox, Loading, PageHead, Stat, fix, pct } from "../components/ui.jsx";

export default function Overview() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const nav = useNavigate();
  const load = () => { setError(null); api.overview().then(setData).catch(setError); };
  useEffect(load, []);
  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!data) return <Loading />;
  const t = data.tasks;
  const records = t.reduce((s, x) => s + (x.n_records || 0), 0);
  const ready = t.filter((x) => x.status === "ready").length;
  const chart = t.filter((x) => x.roc_auc != null).map((x) => ({ name: x.short, "ROC-AUC": x.roc_auc, "PR-AUC": x.pr_auc }));
  return (
    <>
      <PageHead title="Overview dashboard">
        Six independent models, each trained on its own public clinical or survey dataset. All figures below are computed
        from the held-out test sets after training.
      </PageHead>
      <div className="grid g4">
        <Stat label="Prediction models" value={`${ready} / ${t.length}`} hint="ready to serve" />
        <Stat label="Training records" value={records.toLocaleString()} hint="across 6 public datasets" />
        <Stat label="Public datasets" value="6" hint="UCI · Kaggle · CDC BRFSS" />
        <Stat label="Explainability" value="SHAP" hint="TreeExplainer per prediction" />
      </div>
      <div className="grid g2" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Test-set discrimination by task</h3>
          <p className="sub">ROC-AUC and PR-AUC on each task's untouched test split.</p>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={chart} margin={{ left: -18 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="name" fontSize={12} />
              <YAxis domain={[0, 1]} fontSize={12} />
              <Tooltip formatter={(v) => v.toFixed(3)} />
              <Bar dataKey="ROC-AUC" fill="#0e7490" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="PR-AUC" fill="#94a3b8" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Legend />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="card">
          <h3>Outcome prevalence</h3>
          <p className="sub">Share of positive cases in each full dataset — explains why PR-AUC differs between tasks.</p>
          <table className="data">
            <thead><tr><th>Task</th><th>Records</th><th>Positive</th><th className="num">Prevalence</th></tr></thead>
            <tbody>
              {t.map((x) => (
                <tr key={x.key}>
                  <td>{x.name}</td><td>{x.n_records?.toLocaleString() ?? "—"}</td>
                  <td>{x.prevalence?.positive?.toLocaleString() ?? "—"}</td>
                  <td className="num">{x.prevalence ? pct(x.prevalence.positive / (x.prevalence.positive + x.prevalence.negative)) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <h3 style={{ margin: "22px 0 10px" }}>Prediction modules</h3>
      <div className="grid g3">
        {t.map((x) => (
          <div key={x.key} className="card task-card" onClick={() => nav(x.key === "readmission" ? "/readmission" : `/predict?task=${x.key}`)}>
            <h3>{x.name}</h3>
            <p className="sub">{x.dataset}</p>
            <div className="metrics-row">
              <div><b>{fix(x.roc_auc)}</b>ROC-AUC</div>
              <div><b>{fix(x.f1)}</b>F1</div>
              <div><b>{x.n_features ?? "—"}</b>features</div>
            </div>
          </div>
        ))}
      </div>
      <Disclaimer text={data.disclaimer} />
    </>
  );
}
