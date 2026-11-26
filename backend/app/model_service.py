"""Model loading, automatic initialisation, validation, prediction and SHAP."""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from ml.tasks import COMMON_FIELDS, DISEASE_KEYS, TASKS, Task, map_common_to_task
from ml.train import MODELS_DIR, train_task

log = logging.getLogger("caresignal")

DISCLAIMER = (
    "This is a statistical estimate from a machine-learning model trained on a public research "
    "dataset. It is NOT a medical diagnosis and must not be used for clinical decisions. "
    "Consult a qualified healthcare professional."
)
SHAP_NOTE = (
    "SHAP values show how much each input pushed this model's score up or down relative to its "
    "average output (log-odds, before calibration). They describe the model's behaviour, not "
    "medical causes of disease."
)


class ModelNotReadyError(RuntimeError):
    pass


class InputValidationError(ValueError):
    def __init__(self, errors: list[dict]):
        super().__init__("Invalid input")
        self.errors = errors


_lock = threading.Lock()
_models: dict[str, dict] = {}
_explainers: dict[str, Any] = {}
_status: dict[str, str] = {k: "pending" for k in TASKS}
_errors: dict[str, str] = {}


# --------------------------------------------------------------------------- #
# Initialisation
# --------------------------------------------------------------------------- #
def _load(key: str) -> bool:
    path = MODELS_DIR / f"{key}.joblib"
    metrics = MODELS_DIR / f"{key}_metrics.json"
    if not (path.exists() and metrics.exists()):
        return False
    try:
        bundle = joblib.load(path)
        explainer = shap.TreeExplainer(bundle["pipeline"].named_steps["clf"])
    except Exception as exc:  # incompatible or corrupted artifact -> retrain
        log.warning("Could not load %s (%s); it will be retrained.", path.name, exc)
        return False
    with _lock:
        _models[key] = bundle
        _explainers[key] = explainer
        _status[key] = "ready"
    return True


def initialise(train_missing: bool = True) -> None:
    """Load every model; train any that are missing or unloadable."""
    for key in TASKS:
        if _load(key):
            continue
        if not train_missing:
            _status[key] = "missing"
            continue
        _status[key] = "training"
        try:
            log.info("Training model for '%s' (artifact missing)...", key)
            train_task(TASKS[key], verbose=False)
            if not _load(key):
                raise RuntimeError("model trained but could not be loaded")
        except Exception as exc:
            _status[key] = "error"
            _errors[key] = str(exc)
            log.exception("Training failed for %s", key)


def start_background_initialisation() -> None:
    threading.Thread(target=initialise, daemon=True, name="model-init").start()


def status() -> dict:
    return {"models": dict(_status), "errors": dict(_errors),
            "all_ready": all(s == "ready" for s in _status.values())}


def _model(key: str) -> dict:
    if key not in TASKS:
        raise KeyError(key)
    if _status.get(key) != "ready":
        raise ModelNotReadyError(
            f"The {TASKS[key].name} model is {_status.get(key)}. "
            "If it is training, retry in a minute."
        )
    return _models[key]


def load_metrics(key: str) -> dict | None:
    path = MODELS_DIR / f"{key}_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _is_blank(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "") or (isinstance(v, float) and np.isnan(v))


def validate(task: Task, raw: dict) -> tuple[dict, list[str], list[dict]]:
    """Return (clean values, missing optional features, errors)."""
    clean: dict = {}
    missing_optional: list[str] = []
    errors: list[dict] = []
    known = set(task.feature_names)
    for extra in set(raw) - known:
        errors.append({"field": extra, "message": "Unknown field for this prediction."})
    for f in task.features:
        name, v = f["name"], raw.get(f["name"])
        if _is_blank(v):
            if f["required"]:
                errors.append({"field": name, "label": f["label"], "message": "Required value is missing."})
            else:
                missing_optional.append(name)
                clean[name] = np.nan
            continue
        if f["type"] == "number":
            try:
                x = float(v)
            except (TypeError, ValueError):
                errors.append({"field": name, "label": f["label"], "message": "Must be a number."})
                continue
            if not np.isfinite(x) or x < f["min"] or x > f["max"]:
                errors.append({"field": name, "label": f["label"],
                               "message": f"Must be between {f['min']} and {f['max']}{(' ' + f['unit']) if f['unit'] else ''}."})
                continue
            clean[name] = x
        else:
            allowed = [o["value"] for o in f["options"]]
            if str(v) not in allowed:
                errors.append({"field": name, "label": f["label"], "message": f"Must be one of: {', '.join(allowed)}."})
                continue
            clean[name] = str(v)
    return clean, missing_optional, errors


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def risk_level(p: float, threshold: float, high: float) -> str:
    if p >= high:
        return "High"
    if p >= threshold:
        return "Moderate"
    return "Low"


def predict(task_key: str, raw: dict) -> dict:
    task = TASKS[task_key]
    clean, missing_optional, errors = validate(task, raw)
    if errors:
        raise InputValidationError(errors)
    bundle = _model(task_key)
    row = pd.DataFrame([clean], columns=task.feature_names)
    for c in task.categorical:
        row[c] = row[c].astype(object)
    proba = float(bundle["calibrated"].predict_proba(row)[0, 1])

    prep = bundle["pipeline"].named_steps["prep"]
    sv = np.asarray(_explainers[task_key].shap_values(prep.transform(row)))[0]
    base = _explainers[task_key].expected_value
    base = float(np.asarray(base).ravel()[0])
    contrib: dict[str, float] = {}
    for col, val in zip(bundle["col_map"], sv):
        contrib[col] = contrib.get(col, 0.0) + float(val)
    labels = {f["name"]: f for f in task.features}

    def show(name):
        v = clean.get(name)
        if isinstance(v, float) and np.isnan(v):
            return "Not provided (imputed)"
        f = labels[name]
        if f["type"] == "category":
            for o in f["options"]:
                if o["value"] == v:
                    return o["label"]
        return f"{v:g}{(' ' + f['unit']) if f.get('unit') else ''}"

    factors = sorted(
        [{"feature": k, "label": labels[k]["label"], "value": show(k), "shap": round(v, 4),
          "direction": "increases" if v > 0 else "decreases"} for k, v in contrib.items()],
        key=lambda d: -abs(d["shap"]),
    )
    level = risk_level(proba, bundle["threshold"], bundle["high_threshold"])
    warnings = []
    if missing_optional:
        warnings.append(
            "Optional inputs not provided and filled with the training-set median/most frequent value: "
            + ", ".join(labels[m]["label"] for m in missing_optional)
            + ". The estimate is less reliable."
        )
    metrics = load_metrics(task_key) or {}
    return {
        "task": task_key,
        "prediction": task.name,
        "probability": round(proba, 4),
        "risk_level": level,
        "decision_threshold": round(bundle["threshold"], 4),
        "high_risk_threshold": round(bundle["high_threshold"], 4),
        "flagged": proba >= bundle["threshold"],
        "inputs": [{"feature": f["name"], "label": f["label"], "value": show(f["name"]),
                    "provided": f["name"] not in missing_optional} for f in task.features],
        "missing_optional": missing_optional,
        "warnings": warnings,
        "shap": {"base_value": round(base, 4), "factors": factors, "note": SHAP_NOTE},
        "top_factors": factors[:5],
        "model": metrics.get("model", "XGBoost classifier"),
        "model_test_roc_auc": metrics.get("test", {}).get("roc_auc"),
        "dataset": task.dataset_name,
        "population_note": task.population_note,
        "disclaimer": DISCLAIMER,
    }


def predict_multi(diseases: list[str], common: dict, specific: dict[str, dict]) -> dict:
    """Run several disease models on one patient profile; never predict on insufficient data."""
    results = []
    for key in diseases:
        if key not in DISEASE_KEYS:
            results.append({"task": key, "status": "error", "message": "Unknown disease."})
            continue
        task = TASKS[key]
        merged = map_common_to_task(key, common)
        merged.update({k: v for k, v in (specific.get(key) or {}).items() if not _is_blank(v)})
        clean, _, errors = validate(task, merged)
        missing_required = [e for e in errors if e["message"] == "Required value is missing."]
        if errors:
            results.append({
                "task": key, "prediction": task.name,
                "status": "insufficient_data" if len(missing_required) == len(errors) else "invalid_input",
                "errors": errors,
                "message": ("Not predicted: required inputs are missing." if len(missing_required) == len(errors)
                            else "Not predicted: some inputs are invalid."),
            })
            continue
        try:
            res = predict(key, merged)
            res["status"] = "ok"
            results.append(res)
        except ModelNotReadyError as exc:
            results.append({"task": key, "prediction": task.name, "status": "not_ready", "message": str(exc)})
    return {"results": results, "disclaimer": DISCLAIMER, "common_fields": COMMON_FIELDS}
