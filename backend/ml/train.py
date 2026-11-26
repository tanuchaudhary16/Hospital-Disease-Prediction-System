"""Train one model per task on its own public dataset.

Usage (from the backend folder):
    python -m ml.train            # train all tasks
    python -m ml.train stroke ckd # train selected tasks

For every task:
  * stratified train / validation / test split (70 / 15 / 15); the readmission task
    splits by patient so that no patient appears in more than one subset;
  * preprocessing (median imputation + scaling, most-frequent imputation + one-hot)
    is fitted on the training data only, inside the model pipeline;
  * SMOTE (imbalanced-learn) runs inside the pipeline, so it only ever sees
    training data;
  * XGBoost classifier;
  * sigmoid probability calibration fitted on the validation set (SMOTE distorts
    raw probabilities), decision threshold chosen on validation (max F1);
  * metrics are computed once on the untouched test set;
  * global SHAP importance computed on test rows.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.tasks import ROOT_DIR, TASKS, Task

MODELS_DIR = ROOT_DIR / "models"
SEED = 42


def build_pipeline(task: Task) -> ImbPipeline:
    transformers = []
    if task.numeric:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), task.numeric))
    if task.categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), task.categorical))
    steps = [("prep", ColumnTransformer(transformers))]
    if task.use_smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    params = dict(subsample=0.9, colsample_bytree=0.8, eval_metric="logloss",
                  random_state=SEED, n_jobs=4, tree_method="hist")
    params.update(task.xgb_params)
    steps.append(("clf", XGBClassifier(**params)))
    return ImbPipeline(steps)


def split(task: Task, X, y, groups):
    if groups is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
        tr, rest = next(gss.split(X, y, groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
        va_rel, te_rel = next(gss2.split(X.iloc[rest], y.iloc[rest], groups.iloc[rest]))
        va, te = rest[va_rel], rest[te_rel]
        assert not set(groups.iloc[tr]) & set(groups.iloc[te]), "patient leakage"
        return tr, va, te
    idx = np.arange(len(X))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y.iloc[rest], random_state=SEED)
    return tr, va, te


def column_feature_map(task: Task, prep: ColumnTransformer) -> list[str]:
    """Map every transformed column back to the original feature it came from."""
    mapping: list[str] = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            mapping.extend(cols)
        elif name == "cat":
            ohe = trans.named_steps["onehot"]
            for col, cats in zip(cols, ohe.categories_):
                mapping.extend([col] * len(cats))
    return mapping


def monotone_vector(task: Task, prep: ColumnTransformer) -> tuple[int, ...]:
    """Constraint per transformed column: numeric -> given sign; Yes/No one-hot -> 'Yes' gets the
    sign, 'No' the opposite sign; all other columns unconstrained."""
    vec: list[int] = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            vec.extend(int(task.monotone.get(c, 0)) for c in cols)
        elif name == "cat":
            for col, cats in zip(cols, trans.named_steps["onehot"].categories_):
                sign = int(task.monotone.get(col, 0))
                for c in cats:
                    vec.append(sign if c == "Yes" else (-sign if c == "No" else 0))
    return tuple(vec)


def best_f1_threshold(y_true, proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(np.clip(thr[i], 0.01, 0.99))


def curve_points(x, y, n=60):
    if len(x) <= n:
        return [{"x": round(float(a), 4), "y": round(float(b), 4)} for a, b in zip(x, y)]
    idx = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


def train_task(task: Task, verbose: bool = True) -> dict:
    t0 = time.time()
    X, y, groups = task.loader()
    X = X[task.feature_names]
    tr, va, te = split(task, X, y, groups)
    Xtr, ytr, Xva, yva, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], X.iloc[te], y.iloc[te]

    pipe = build_pipeline(task)
    if task.monotone:
        layout = clone(pipe.named_steps["prep"]).fit(Xtr)
        pipe.named_steps["clf"].set_params(monotone_constraints=monotone_vector(task, layout))
    pipe.fit(Xtr, ytr)

    calibrated = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
    calibrated.fit(Xva, yva)

    p_va = calibrated.predict_proba(Xva)[:, 1]
    threshold = best_f1_threshold(yva.values, p_va)
    high = float(threshold + (1 - threshold) / 2)

    p_te = calibrated.predict_proba(Xte)[:, 1]
    pred = (p_te >= threshold).astype(int)
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(yte, p_te)
    prec_c, rec_c, _ = precision_recall_curve(yte, p_te)

    smote_counts = None
    if task.use_smote:
        Xt = pipe.named_steps["prep"].transform(Xtr)
        _, ys = SMOTE(random_state=SEED).fit_resample(Xt, ytr)
        smote_counts = {"negative": int((ys == 0).sum()), "positive": int((ys == 1).sum())}

    # Global SHAP importance on (up to) 1,000 test rows.
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    col_map = column_feature_map(task, prep)
    sample = Xte.sample(min(1000, len(Xte)), random_state=SEED)
    explainer = shap.TreeExplainer(clf)
    sv = np.asarray(explainer.shap_values(prep.transform(sample)))
    per_col = np.abs(sv).mean(axis=0)
    importance: dict[str, float] = {}
    for col, val in zip(col_map, per_col):
        importance[col] = importance.get(col, 0.0) + float(val)
    labels = {f["name"]: f["label"] for f in task.features}
    global_shap = sorted(
        [{"feature": k, "label": labels[k], "mean_abs_shap": round(v, 5)} for k, v in importance.items()],
        key=lambda d: -d["mean_abs_shap"],
    )

    def counts(s):
        return {"negative": int((s == 0).sum()), "positive": int((s == 1).sum())}

    metrics = {
        "task": task.key,
        "name": task.name,
        "model": "XGBoost classifier" + (" + SMOTE (training only)" if task.use_smote else "") + " + sigmoid calibration",
        "decision_threshold": round(threshold, 4),
        "high_risk_threshold": round(high, 4),
        "test": {
            "n": int(len(yte)),
            "accuracy": round(float(accuracy_score(yte, pred)), 4),
            "precision": round(float(precision_score(yte, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(yte, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(yte, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(yte, p_te)), 4),
            "pr_auc": round(float(average_precision_score(yte, p_te)), 4),
            "prevalence": round(float(yte.mean()), 4),
            "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        },
        "curves": {"roc": curve_points(fpr, tpr), "pr": curve_points(rec_c[::-1], prec_c[::-1])},
        "class_distribution": {
            "full": counts(y), "train": counts(ytr), "validation": counts(yva), "test": counts(yte),
            "train_after_smote": smote_counts,
        },
        "split": {"train": int(len(tr)), "validation": int(len(va)), "test": int(len(te)),
                  "method": "Grouped by patient (GroupShuffleSplit)" if groups is not None else "Stratified random split"},
        "global_shap": global_shap,
        "n_records": int(len(X)),
        "n_features": len(task.feature_names),
        "hyperparameters": {k: v for k, v in clf.get_params().items()
                            if k in ("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree")},
        "monotone_constraints": task.monotone,
        "missing_rate": {c: round(float(X[c].isna().mean()), 4) for c in task.feature_names},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds": round(time.time() - t0, 1),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "shap": shap.__version__},
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "task": task.key, "pipeline": pipe, "calibrated": calibrated, "threshold": threshold,
        "high_threshold": high, "col_map": col_map, "features": task.feature_names,
        "training_medians": {c: float(Xtr[c].median()) for c in task.numeric},
        "versions": metrics["versions"],
    }, MODELS_DIR / f"{task.key}.joblib")
    (MODELS_DIR / f"{task.key}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verbose:
        m = metrics["test"]
        print(f"[{task.key:11s}] n={len(X):>6} ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} "
              f"F1={m['f1']:.3f} thr={threshold:.3f} ({metrics['training_seconds']}s)")
    return metrics


def main(argv: list[str]) -> None:
    keys = argv or list(TASKS)
    for k in keys:
        if k not in TASKS:
            raise SystemExit(f"Unknown task '{k}'. Choose from: {', '.join(TASKS)}")
        train_task(TASKS[k])


if __name__ == "__main__":
    main(sys.argv[1:])
