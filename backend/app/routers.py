from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import model_service
from ml.tasks import COMMON_FIELDS, DISEASE_KEYS, TASKS

router = APIRouter()


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(default_factory=dict)


class MultiRequest(BaseModel):
    diseases: list[str] = Field(default_factory=list)
    common: dict[str, Any] = Field(default_factory=dict)
    specific: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _task_or_404(key: str):
    if key not in TASKS:
        raise HTTPException(404, f"Unknown prediction type '{key}'. Valid: {', '.join(TASKS)}")
    return TASKS[key]


@router.get("/health")
def health():
    return {"status": "ok", **model_service.status()}


@router.get("/tasks")
def tasks():
    return {"tasks": [t.public_spec() for t in TASKS.values()], "disease_keys": DISEASE_KEYS,
            "common_fields": COMMON_FIELDS, "disclaimer": model_service.DISCLAIMER}


@router.get("/tasks/{key}")
def task(key: str):
    return _task_or_404(key).public_spec()


@router.get("/metrics")
def metrics():
    return {"metrics": {k: model_service.load_metrics(k) for k in TASKS}}


@router.get("/metrics/{key}")
def metrics_one(key: str):
    _task_or_404(key)
    m = model_service.load_metrics(key)
    if m is None:
        raise HTTPException(503, "Metrics not available yet; the model is still being trained.")
    return m


@router.get("/overview")
def overview():
    out = []
    for k, t in TASKS.items():
        m = model_service.load_metrics(k) or {}
        out.append({
            "key": k, "name": t.name, "short": t.short, "dataset": t.dataset_name,
            "status": model_service.status()["models"].get(k),
            "n_records": m.get("n_records"), "n_features": m.get("n_features"),
            "prevalence": (m.get("class_distribution", {}).get("full", {}) or None),
            "roc_auc": m.get("test", {}).get("roc_auc"), "pr_auc": m.get("test", {}).get("pr_auc"),
            "f1": m.get("test", {}).get("f1"), "trained_at": m.get("trained_at"),
        })
    return {"tasks": out, "disclaimer": model_service.DISCLAIMER}


@router.get("/info")
def info():
    out = []
    for k, t in TASKS.items():
        m = model_service.load_metrics(k) or {}
        out.append({
            "key": k, "name": t.name, "target": t.target_description,
            "dataset": {"name": t.dataset_name, "source": t.dataset_source, "citation": t.dataset_citation,
                        "license": t.dataset_license, "files": t.dataset_files, "population": t.population_note},
            "feature_rationale": t.feature_rationale,
            "features": [{"name": f["name"], "label": f["label"], "type": f["type"], "required": f["required"],
                          "unit": f.get("unit", ""), "missing_rate": (m.get("missing_rate") or {}).get(f["name"])}
                         for f in t.features],
            "model": m.get("model"), "hyperparameters": m.get("hyperparameters"), "split": m.get("split"),
            "uses_smote": t.use_smote, "decision_threshold": m.get("decision_threshold"),
            "high_risk_threshold": m.get("high_risk_threshold"), "limitations": t.limitations,
            "versions": m.get("versions"), "trained_at": m.get("trained_at"),
        })
    return {"tasks": out}


@router.post("/predict/{key}")
def predict(key: str, body: PredictRequest):
    _task_or_404(key)
    try:
        return model_service.predict(key, body.features)
    except model_service.InputValidationError as exc:
        raise HTTPException(422, {"message": "Some inputs are missing or invalid.", "errors": exc.errors}) from exc
    except model_service.ModelNotReadyError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/predict-multi")
def predict_multi(body: MultiRequest):
    if not body.diseases:
        raise HTTPException(422, {"message": "Select at least one disease.", "errors": []})
    return model_service.predict_multi(body.diseases, body.common, body.specific)
