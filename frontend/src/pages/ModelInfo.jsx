import { useEffect, useState } from "react";
import { api } from "../api.js";
import { ErrorBox, Loading, PageHead, pct } from "../components/ui.jsx";

export default function ModelInfo() {
  const [d, setD] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api.info().then(setD).catch(setError); }, []);
  if (error) return <ErrorBox error={error} />;
  if (!d) return <Loading />;
  return (
    <>
      <PageHead title="Dataset & model information">
        Every task uses a separate, publicly available dataset and a separate model. Source and attribution details are also in
        data/SOURCES.md inside the project.
      </PageHead>
      {d.tasks.map((t, i) => (
        <details key={t.key} className="acc" open={i === 0}>
          <summary>{t.name}<span className="chip">{t.dataset.name}</span></summary>
          <div className="body grid g2">
            <div>
              <h4 style={{ marginBottom: 8 }}>Dataset</h4>
              <dl className="kv">
                <dt>Prediction target</dt><dd>{t.target}</dd>
                <dt>Source</dt><dd>{t.dataset.source}</dd>
                <dt>Citation</dt><dd>{t.dataset.citation}</dd>
                <dt>Licence</dt><dd>{t.dataset.license}</dd>
                <dt>Population</dt><dd>{t.dataset.population}</dd>
                <dt>Bundled files</dt><dd>{t.dataset.files.map((f) => <code key={f} style={{ display: "block" }}>{f}</code>)}</dd>
              </dl>
              <h4 style={{ margin: "14px 0 8px" }}>Model</h4>
              <dl className="kv">
                <dt>Algorithm</dt><dd>{t.model}</dd>
                <dt>Split</dt><dd>{t.split && `${t.split.method}: ${t.split.train.toLocaleString()} train / ${t.split.validation.toLocaleString()} validation / ${t.split.test.toLocaleString()} test`}</dd>
                <dt>Class imbalance</dt><dd>{t.uses_smote ? "SMOTE on the training split only (inside the pipeline)" : "Not required (classes roughly balanced)"}</dd>
                <dt>Thresholds</dt><dd>Low &lt; {pct(t.decision_threshold)} ≤ Moderate &lt; {pct(t.high_risk_threshold)} ≤ High</dd>
                <dt>Hyperparameters</dt><dd>{t.hyperparameters && Object.entries(t.hyperparameters).map(([k, v]) => `${k}=${v}`).join(", ")}</dd>
                <dt>Trained</dt><dd>{t.trained_at} ({t.versions && Object.entries(t.versions).map(([k, v]) => `${k} ${v}`).join(", ")})</dd>
              </dl>
              <h4 style={{ margin: "14px 0 8px" }}>Limitations</h4>
              <ul style={{ margin: 0, paddingLeft: 18 }}>{t.limitations.map((l) => <li key={l}>{l}</li>)}</ul>
            </div>
            <div>
              <h4 style={{ marginBottom: 8 }}>Features used ({t.features.length})</h4>
              <p className="sub">{t.feature_rationale}</p>
              <table className="data">
                <thead><tr><th>Feature</th><th>Type</th><th>Input</th><th className="num">Missing in data</th></tr></thead>
                <tbody>{t.features.map((f) => (
                  <tr key={f.name}><td>{f.label}{f.unit ? ` (${f.unit})` : ""}</td><td>{f.type}</td><td>{f.required ? "Required" : "Optional"}</td>
                    <td className="num">{f.missing_rate == null ? "—" : pct(f.missing_rate)}</td></tr>))}</tbody>
              </table>
            </div>
          </div>
        </details>
      ))}
      <div className="card">
        <h3>Shared processing pipeline</h3>
        <ol style={{ margin: "8px 0 0", paddingLeft: 18 }}>
          <li>Dataset-specific cleaning (e.g. zero values in Pima glucose/BMI treated as missing; deaths and hospice discharges removed from readmission data).</li>
          <li>Split into train (70%), validation (15%) and test (15%) — stratified, or grouped by patient for readmission.</li>
          <li>Preprocessing fitted on training data only: median imputation + standard scaling for numbers; most-frequent imputation + one-hot encoding for categories.</li>
          <li>SMOTE oversampling inside the training pipeline for imbalanced tasks (never applied to validation, test or live inputs).</li>
          <li>XGBoost classifier with monotonic constraints for well-established risk directions (e.g. higher creatinine cannot lower CKD risk).</li>
          <li>Sigmoid probability calibration and decision-threshold selection on the validation set.</li>
          <li>Single evaluation on the untouched test set; the exact fitted pipeline is saved and reused at prediction time.</li>
        </ol>
      </div>
    </>
  );
}
