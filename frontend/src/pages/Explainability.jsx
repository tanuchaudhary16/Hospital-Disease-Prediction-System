import { useEffect, useState } from "react";
import { api } from "../api.js";
import { GlobalShapBars, ShapBars } from "../components/Shap.jsx";
import { ErrorBox, Loading, PageHead, pct } from "../components/ui.jsx";
import { useApp } from "../state.jsx";

export default function Explainability() {
  const { report } = useApp();
  const [m, setM] = useState(null);
  const [error, setError] = useState(null);
  const [key, setKey] = useState(report?.results?.[0]?.task || "readmission");
  useEffect(() => { api.metrics().then((d) => setM(d.metrics)).catch(setError); }, []);
  const local = report?.results?.find((r) => r.task === key);
  return (
    <>
      <PageHead title="SHAP explainability">
        SHAP (SHapley Additive exPlanations) attributes a model's output to its inputs. Values are in the model's log-odds space:
        positive values raise the model's score, negative values lower it. They explain <b>the model</b>, not the biology of disease —
        a feature with a large SHAP value is not necessarily a medical cause.
      </PageHead>
      <ErrorBox error={error} />
      {!m ? <Loading /> : (
        <>
          <div className="tabs">
            {Object.entries(m).map(([k, v]) => v && <button key={k} className={`tab ${k === key ? "active" : ""}`} onClick={() => setKey(k)}>{v.name}</button>)}
          </div>
          <div className="grid g2">
            <div className="card">
              <h3>Global feature importance</h3>
              <p className="sub">Mean |SHAP| over up to 1,000 test records — how strongly each input moves this model on average.</p>
              <GlobalShapBars items={m[key].global_shap} limit={15} />
            </div>
            <div className="card">
              <h3>Latest patient explanation</h3>
              {local ? (
                <>
                  <p className="sub">{local.prediction}: {pct(local.probability)} ({local.risk_level} risk). Base value (average model output, log-odds): {local.shap.base_value}</p>
                  <ShapBars factors={local.shap.factors} limit={20} />
                  <p className="sub" style={{ marginTop: 10 }}>{local.shap.note}</p>
                </>
              ) : (
                <div className="empty"><h3>No prediction for this model yet</h3>Run a prediction for {m[key].name} to see its local explanation here.</div>
              )}
            </div>
          </div>
        </>
      )}
    </>
  );
}
