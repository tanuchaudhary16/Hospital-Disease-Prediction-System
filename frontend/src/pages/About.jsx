import { Disclaimer, PageHead } from "../components/ui.jsx";

export default function About() {
  return (
    <>
      <PageHead title="About CareSignal" />
      <div className="grid g2">
        <div className="card">
          <h3>Purpose</h3>
          <p>
            CareSignal is an academic healthcare-analytics prototype. It demonstrates how separate, disease-specific machine-learning
            models trained on reputable public datasets can estimate 30-day hospital readmission and the risk of diabetes, heart disease,
            chronic kidney disease, COPD and stroke, and how SHAP can make each estimate transparent.
          </p>
          <h3 style={{ marginTop: 14 }}>Technology</h3>
          <p>FastAPI · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · SHAP · React · Vite · Recharts</p>
        </div>
        <div className="card">
          <h3>Important limitations</h3>
          <ul style={{ paddingLeft: 18, margin: 0 }}>
            <li>Predictions are statistical estimates, not diagnoses. They have not been clinically validated.</li>
            <li>Each model reflects the population of its training dataset (for example, Pima women, Cleveland angiography patients, US BRFSS survey respondents).</li>
            <li>Several datasets are small or decades old; performance in other settings may be lower.</li>
            <li>SHAP values describe how the model uses inputs, not what causes disease.</li>
            <li>No patient data is stored on the server; the last report is kept only in your browser.</li>
          </ul>
        </div>
      </div>
      <Disclaimer text="This software is for education and research only. It is not a medical device, does not provide a medical diagnosis, and must not be used to make or replace clinical decisions. Always consult a qualified healthcare professional." />
    </>
  );
}
