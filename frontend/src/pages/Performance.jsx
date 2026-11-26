import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api.js";
import { ErrorBox, Loading, PageHead, Stat, fix, pct } from "../components/ui.jsx";

function Curve({ points, xLabel, yLabel, diagonal }) {
  const data = points.map((p) => ({ x: p.x, y: p.y, d: diagonal ? p.x : undefined }));
  return (
    <ResponsiveContainer width="100%" height={230}>
      <LineChart data={data} margin={{ left: -10, bottom: 14 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis dataKey="x" type="number" domain={[0, 1]} fontSize={11} label={{ value: xLabel, position: "insideBottom", offset: -6, fontSize: 11 }} />
        <YAxis domain={[0, 1]} fontSize={11} label={{ value: yLabel, angle: -90, position: "insideLeft", offset: 18, fontSize: 11 }} />
        <Tooltip formatter={(v) => Number(v).toFixed(3)} labelFormatter={(v) => `${xLabel}: ${Number(v).toFixed(3)}`} />
        <Line dataKey="y" stroke="#0e7490" dot={false} strokeWidth={2} isAnimationActive={false} name={yLabel} />
        {diagonal && <Line dataKey="d" stroke="#94a3b8" strokeDasharray="4 4" dot={false} isAnimationActive={false} name="Chance" />}
      </LineChart>
    </ResponsiveContainer>
  );
}

export default function Performance() {
  const [m, setM] = useState(null);
  const [error, setError] = useState(null);
  const [key, setKey] = useState("readmission");
  useEffect(() => { api.metrics().then((d) => setM(d.metrics)).catch(setError); }, []);
  if (error) return <ErrorBox error={error} />;
  if (!m) return <Loading />;
  const x = m[key];
  if (!x) return <ErrorBox error={{ message: "Metrics are not available yet (model still training)." }} />;
  const t = x.test, cm = t.confusion_matrix, cd = x.class_distribution;
  return (
    <>
      <PageHead title="Model performance">
        All metrics are calculated on each task's held-out test set, using the decision threshold chosen on the separate validation set.
      </PageHead>
      <div className="tabs">
        {Object.entries(m).map(([k, v]) => v && <button key={k} className={`tab ${k === key ? "active" : ""}`} onClick={() => setKey(k)}>{v.name}</button>)}
      </div>
      <div className="grid g4">
        <Stat label="Accuracy" value={pct(t.accuracy)} />
        <Stat label="Precision" value={pct(t.precision)} />
        <Stat label="Recall (sensitivity)" value={pct(t.recall)} />
        <Stat label="F1-score" value={fix(t.f1)} />
        <Stat label="ROC-AUC" value={fix(t.roc_auc)} />
        <Stat label="PR-AUC" value={fix(t.pr_auc)} hint={`baseline = prevalence ${pct(t.prevalence)}`} />
        <Stat label="Decision threshold" value={pct(x.decision_threshold)} hint="max F1 on validation" />
        <Stat label="Test records" value={t.n.toLocaleString()} hint={x.split.method} />
      </div>
      <div className="grid g3" style={{ marginTop: 16 }}>
        <div className="card"><h3>ROC curve</h3><p className="sub">Test set, AUC {fix(t.roc_auc)}</p>
          <Curve points={x.curves.roc} xLabel="False positive rate" yLabel="True positive rate" diagonal /></div>
        <div className="card"><h3>Precision–recall curve</h3><p className="sub">Test set, AP {fix(t.pr_auc)}</p>
          <Curve points={x.curves.pr} xLabel="Recall" yLabel="Precision" /></div>
        <div className="card"><h3>Confusion matrix</h3><p className="sub">At threshold {pct(x.decision_threshold)}</p>
          <div className="cm">
            <div className="h" /><div className="h">Predicted negative</div><div className="h">Predicted positive</div>
            <div className="h">Actual negative</div><div className="tn"><b>{cm.tn.toLocaleString()}</b>TN</div><div className="fp"><b>{cm.fp.toLocaleString()}</b>FP</div>
            <div className="h">Actual positive</div><div className="fn"><b>{cm.fn.toLocaleString()}</b>FN</div><div className="tp"><b>{cm.tp.toLocaleString()}</b>TP</div>
          </div>
        </div>
      </div>
      <div className="grid g2" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Class distribution</h3>
          <p className="sub">SMOTE is applied to the training split only; validation and test keep the real distribution.</p>
          <table className="data">
            <thead><tr><th>Subset</th><th className="num">Negative</th><th className="num">Positive</th><th className="num">Positive %</th></tr></thead>
            <tbody>
              {[["Full dataset", cd.full], ["Training", cd.train], ["Training after SMOTE", cd.train_after_smote], ["Validation", cd.validation], ["Test", cd.test]].map(([n, c]) => c && (
                <tr key={n}><td>{n}</td><td className="num">{c.negative.toLocaleString()}</td><td className="num">{c.positive.toLocaleString()}</td>
                  <td className="num">{pct(c.positive / (c.positive + c.negative))}</td></tr>))}
            </tbody>
          </table>
        </div>
        <div className="card">
          <h3>Comparison across tasks</h3>
          <p className="sub">Test-set metrics for every model.</p>
          <table className="data">
            <thead><tr><th>Task</th><th className="num">ROC-AUC</th><th className="num">PR-AUC</th><th className="num">F1</th><th className="num">Recall</th></tr></thead>
            <tbody>{Object.values(m).filter(Boolean).map((v) => (
              <tr key={v.task}><td>{v.name}</td><td className="num">{fix(v.test.roc_auc)}</td><td className="num">{fix(v.test.pr_auc)}</td>
                <td className="num">{fix(v.test.f1)}</td><td className="num">{pct(v.test.recall)}</td></tr>))}</tbody>
          </table>
          <p className="sub" style={{ marginTop: 10 }}>Small datasets (heart 303, CKD 400, diabetes 768) give test sets of 46–116 records, so their metrics are uncertain.</p>
        </div>
      </div>
    </>
  );
}
