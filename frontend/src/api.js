const API_BASE = import.meta.env.VITE_API_URL || "";

export class ApiError extends Error {
  constructor(message, status, errors = []) {
    super(message);
    this.status = status;
    this.errors = errors;
  }
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
  } catch {
    throw new ApiError("Cannot reach the backend. Make sure the FastAPI server is running on port 8000.", 0);
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const d = data.detail;
    if (d && typeof d === "object") throw new ApiError(d.message || "Request failed", response.status, d.errors || []);
    throw new ApiError(typeof d === "string" ? d : `Request failed (${response.status})`, response.status);
  }
  return data;
}

export const api = {
  health: () => request("/api/health"),
  tasks: () => request("/api/tasks"),
  overview: () => request("/api/overview"),
  metrics: () => request("/api/metrics"),
  info: () => request("/api/info"),
  predict: (key, features) => request(`/api/predict/${key}`, { method: "POST", body: JSON.stringify({ features }) }),
  predictMulti: (body) => request("/api/predict-multi", { method: "POST", body: JSON.stringify(body) }),
};
