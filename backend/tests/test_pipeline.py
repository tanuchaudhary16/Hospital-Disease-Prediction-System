"""Data-pipeline guarantees: no patient leakage, SMOTE only on training data."""
import numpy as np

from ml.tasks import TASKS
from ml.train import build_pipeline, split


def test_readmission_split_has_no_patient_overlap():
    t = TASKS["readmission"]
    X, y, g = t.loader()
    tr, va, te = split(t, X, y, g)
    assert not set(g.iloc[tr]) & set(g.iloc[te])
    assert not set(g.iloc[tr]) & set(g.iloc[va])


def test_smote_is_inside_pipeline_only():
    t = TASKS["stroke"]
    pipe = build_pipeline(t)
    assert "smote" in pipe.named_steps
    X, y, _ = t.loader()
    pipe.fit(X[t.feature_names].iloc[:3000], y.iloc[:3000])
    # imblearn samplers are skipped at prediction time: output length equals input length
    assert len(pipe.predict_proba(X[t.feature_names].iloc[3000:3100])) == 100


def test_datasets_load_with_expected_sizes():
    sizes = {"readmission": 99340, "diabetes": 768, "heart": 303, "ckd": 400, "stroke": 5109, "copd": 210084}
    for k, n in sizes.items():
        X, y, _ = TASKS[k].loader()
        assert len(X) == n and set(np.unique(y)) == {0, 1}
