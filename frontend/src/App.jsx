import { NavLink, Route, Routes } from "react-router-dom";
import About from "./pages/About.jsx";
import Explainability from "./pages/Explainability.jsx";
import ModelInfo from "./pages/ModelInfo.jsx";
import MultiDisease from "./pages/MultiDisease.jsx";
import Overview from "./pages/Overview.jsx";
import PatientPrediction from "./pages/PatientPrediction.jsx";
import Performance from "./pages/Performance.jsx";
import Readmission from "./pages/Readmission.jsx";
import RiskReport from "./pages/RiskReport.jsx";
import { useApp } from "./state.jsx";

const NAV = [
  ["Dashboard", [["/", "◫", "Overview"]]],
  ["Prediction", [["/predict", "✚", "Patient Prediction"], ["/readmission", "↻", "30-Day Readmission"], ["/multi", "▦", "Multi-Disease"]]],
  ["Insights", [["/performance", "▤", "Model Performance"], ["/explainability", "◐", "SHAP / Explainability"], ["/report", "▣", "Patient Risk Report"]]],
  ["Reference", [["/info", "ⓘ", "Dataset / Model Info"], ["/about", "?", "About"]]],
];

function ServerStatus() {
  const { health } = useApp();
  if (!health) return <span><span className="status-dot dot-err" />Backend offline</span>;
  if (health.all_ready) return <span><span className="status-dot dot-ok" />All 6 models ready</span>;
  const waiting = Object.entries(health.models).filter(([, s]) => s !== "ready").map(([k, s]) => `${k}: ${s}`);
  return <span><span className="status-dot dot-wait" />Preparing models… {waiting.join(", ")}</span>;
}

export default function App() {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">CS</div>
          <div><h1>CareSignal</h1><p>Healthcare risk analytics</p></div>
        </div>
        {NAV.map(([section, items]) => (
          <div key={section}>
            <div className="nav-section">{section}</div>
            <nav>
              {items.map(([to, icon, label]) => (
                <NavLink key={to} to={to} end={to === "/"}><span className="nav-icon">{icon}</span>{label}</NavLink>
              ))}
            </nav>
          </div>
        ))}
        <div className="sidebar-note">Research prototype — estimates are not medical diagnoses.</div>
      </aside>
      <main className="content">
        <header className="topbar">
          <div>
            <strong>Readmission &amp; multi-disease risk analytics</strong>
            <span><ServerStatus /></span>
          </div>
          <a className="btn ghost" href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">API docs</a>
        </header>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/predict" element={<PatientPrediction />} />
          <Route path="/readmission" element={<Readmission />} />
          <Route path="/multi" element={<MultiDisease />} />
          <Route path="/performance" element={<Performance />} />
          <Route path="/explainability" element={<Explainability />} />
          <Route path="/report" element={<RiskReport />} />
          <Route path="/info" element={<ModelInfo />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<Overview />} />
        </Routes>
      </main>
    </div>
  );
}
