import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../api.js";
import DynamicForm from "../components/DynamicForm.jsx";
import ResultPanel from "../components/Result.jsx";
import { ErrorBox, Loading, PageHead } from "../components/ui.jsx";
import { EXAMPLES } from "../examples.js";
import { useApp } from "../state.jsx";

export function PredictionWorkspace({ taskKey }) {
  const { taskByKey, setReport } = useApp();
  const task = taskByKey(taskKey);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  if (!task) return <Loading />;

  const submit = async (payload) => {
    setBusy(true); setError(null);
    try {
      const r = await api.predict(taskKey, payload);
      setResult(r);
      setReport({ kind: "single", created: new Date().toISOString(), results: [r] });
    } catch (e) {
      setError(e); setResult(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="split">
      <div className="card">
        <h3>{task.name}</h3>
        <p className="sub">{task.target}</p>
        <div className="alert info">Population: {task.population_note}</div>
        <DynamicForm key={taskKey} task={task} onSubmit={submit} busy={busy} example={EXAMPLES[taskKey]} />
      </div>
      <div>
        <ErrorBox error={error} />
        {result && result.task === taskKey ? <ResultPanel result={result} /> : (
          <div className="card empty">
            <h3>No prediction yet</h3>
            Fill in the required inputs and select <b>Estimate risk</b>. Required fields are marked *.
          </div>
        )}
      </div>
    </div>
  );
}

export default function PatientPrediction() {
  const { spec, specError, loadSpec } = useApp();
  const [params, setParams] = useSearchParams();
  if (specError) return <ErrorBox error={{ message: specError }} onRetry={loadSpec} />;
  if (!spec) return <Loading />;
  const key = params.get("task") || "diabetes";
  return (
    <>
      <PageHead title="Patient prediction">
        Choose a prediction type. Each type uses its own model and its own clinically relevant inputs from the dataset it was trained on.
      </PageHead>
      <div className="tabs">
        {spec.tasks.map((t) => (
          <button key={t.key} className={`tab ${t.key === key ? "active" : ""}`} onClick={() => setParams({ task: t.key })}>{t.name}</button>
        ))}
      </div>
      <PredictionWorkspace taskKey={key} />
    </>
  );
}
