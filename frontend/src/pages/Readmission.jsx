import { useEffect, useState } from "react";
import { api } from "../api.js";
import { PageHead, Stat, fix, pct } from "../components/ui.jsx";
import { PredictionWorkspace } from "./PatientPrediction.jsx";

export default function Readmission() {
  const [m, setM] = useState(null);
  useEffect(() => { api.metrics().then((d) => setM(d.metrics.readmission)).catch(() => {}); }, []);
  const full = m?.class_distribution.full;
  return (
    <>
      <PageHead title="30-day readmission prediction">
        Estimates the chance that a hospitalised patient with diabetes is readmitted within 30 days, from encounter and utilisation
        data (UCI Diabetes 130-US Hospitals, 1999–2008). The model is trained with a patient-grouped split so no patient appears in both training and test data.
      </PageHead>
      {m && (
        <div className="grid g4" style={{ marginBottom: 16 }}>
          <Stat label="Hospital encounters" value={m.n_records.toLocaleString()} hint="after excluding deaths / hospice" />
          <Stat label="Readmitted < 30 days" value={pct(full.positive / (full.positive + full.negative))} hint={`${full.positive.toLocaleString()} encounters`} />
          <Stat label="Test ROC-AUC" value={fix(m.test.roc_auc)} hint={`PR-AUC ${fix(m.test.pr_auc)}`} />
          <Stat label="Test recall at threshold" value={pct(m.test.recall)} hint={`precision ${pct(m.test.precision)}`} />
        </div>
      )}
      <PredictionWorkspace taskKey="readmission" />
    </>
  );
}
