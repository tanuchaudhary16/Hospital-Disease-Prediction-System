import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "./api.js";

const Ctx = createContext(null);
const STORE_KEY = "caresignal.lastReport";

function readStored() {
  try {
    return JSON.parse(localStorage.getItem(STORE_KEY) || "null");
  } catch {
    return null;
  }
}

export function AppProvider({ children }) {
  const [spec, setSpec] = useState(null);
  const [health, setHealth] = useState(null);
  const [specError, setSpecError] = useState(null);
  const [report, setReportState] = useState(readStored);

  const loadSpec = useCallback(() => {
    api.tasks().then((d) => { setSpec(d); setSpecError(null); }).catch((e) => setSpecError(e.message));
  }, []);

  useEffect(() => {
    loadSpec();
    let timer;
    const poll = () =>
      api.health()
        .then((h) => { setHealth(h); if (!h.all_ready) timer = setTimeout(poll, 4000); })
        .catch(() => { setHealth(null); timer = setTimeout(poll, 4000); });
    poll();
    return () => clearTimeout(timer);
  }, [loadSpec]);

  const setReport = useCallback((r) => {
    setReportState(r);
    try { localStorage.setItem(STORE_KEY, JSON.stringify(r)); } catch { /* storage unavailable */ }
  }, []);

  const taskByKey = (k) => spec?.tasks.find((t) => t.key === k);

  return (
    <Ctx.Provider value={{ spec, specError, loadSpec, health, report, setReport, taskByKey }}>
      {children}
    </Ctx.Provider>
  );
}

export const useApp = () => useContext(Ctx);
