"""End-to-end API tests: every task, validation, multi-disease, metrics."""
import pytest

from ml.tasks import TASKS

SAMPLES = {
    "readmission": {
        "age": "[70-80)", "gender": "Female", "admission_type": "Emergency",
        "admission_source": "Emergency room", "discharge_disposition": "Home with health service",
        "time_in_hospital": 6, "num_lab_procedures": 55, "num_procedures": 1, "num_medications": 20,
        "number_diagnoses": 9, "number_outpatient": 0, "number_emergency": 1, "number_inpatient": 2,
        "primary_diagnosis": "Circulatory", "A1Cresult": ">8", "max_glu_serum": "Not measured",
        "insulin": "Up", "medication_change": "Yes", "diabetes_medication": "Yes",
    },
    "diabetes": {"Glucose": 155, "BMI": 33.6, "Age": 50, "BloodPressure": 72, "Pregnancies": 2},
    "heart": {"age": 63, "sex": "Male", "cp": "Asymptomatic", "trestbps": 145, "chol": 233, "fbs": "Yes",
              "restecg": "Left ventricular hypertrophy", "thalach": 150, "exang": "No", "oldpeak": 2.3,
              "slope": "Downsloping", "ca": 0, "thal": "Fixed defect"},
    "ckd": {"age": 48, "bp": 80, "sc": 1.2, "bu": 36, "hemo": 15.4, "htn": "Yes", "dm": "Yes"},
    "stroke": {"age": 67, "gender": "Male", "hypertension": "No", "heart_disease": "Yes",
               "avg_glucose_level": 228.7, "bmi": 36.6, "smoking_status": "formerly smoked"},
    "copd": {"AgeCategory": "65-69", "Sex": "Female", "SmokerStatus": "Smoker", "BMI": 24.0, "HasAsthma": "No",
             "GeneralHealth": "Fair", "PhysicalHealthDays": 10, "DifficultyWalking": "Yes",
             "PhysicalActivities": "No", "HadHeartAttack": "No", "HasAngina": "No"},
}


def test_health(client):
    r = client.get("/api/health").json()
    assert r["all_ready"], r


def test_tasks_spec(client):
    d = client.get("/api/tasks").json()
    assert {t["key"] for t in d["tasks"]} == set(TASKS)


@pytest.mark.parametrize("key", list(TASKS))
def test_predict_each_task(client, key):
    r = client.post(f"/api/predict/{key}", json={"features": SAMPLES[key]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert 0 <= d["probability"] <= 1
    assert d["risk_level"] in {"Low", "Moderate", "High"}
    assert len(d["shap"]["factors"]) == len(TASKS[key].features)
    assert "NOT a medical diagnosis" in d["disclaimer"]


@pytest.mark.parametrize("key", list(TASKS))
def test_missing_required_rejected(client, key):
    r = client.post(f"/api/predict/{key}", json={"features": {}})
    assert r.status_code == 422
    assert all(e["message"] == "Required value is missing." for e in r.json()["detail"]["errors"])


def test_out_of_range_and_bad_category(client):
    bad = dict(SAMPLES["ckd"], sc=-3, htn="Maybe")
    r = client.post("/api/predict/ckd", json={"features": bad})
    assert r.status_code == 422
    fields = {e["field"] for e in r.json()["detail"]["errors"]}
    assert fields == {"sc", "htn"}


def test_optional_missing_warns(client):
    d = client.post("/api/predict/diabetes", json={"features": SAMPLES["diabetes"]}).json()
    assert set(d["missing_optional"]) == {"DiabetesPedigreeFunction", "SkinThickness", "Insulin"}
    assert d["warnings"]


def test_unknown_task(client):
    assert client.post("/api/predict/cancer", json={"features": {}}).status_code == 404


def test_multi_disease(client):
    body = {
        "diseases": ["diabetes", "heart", "ckd", "copd", "stroke"],
        "common": {"age": 58, "sex": "Male", "bmi": 31.2, "smoking": "former", "hypertension": "Yes",
                   "diabetes": "No", "heart_disease": "No"},
        "specific": {"diabetes": {"Glucose": 160, "BloodPressure": 88, "Pregnancies": 0},
                     "ckd": {"bp": 90, "sc": 2.1, "bu": 60, "hemo": 10.5},
                     "stroke": {"avg_glucose_level": 140},
                     "copd": {k: SAMPLES["copd"][k] for k in ["HasAsthma", "GeneralHealth", "PhysicalHealthDays",
                                                             "DifficultyWalking", "PhysicalActivities",
                                                             "HadHeartAttack", "HasAngina"]}},
    }
    res = {r["task"]: r for r in client.post("/api/predict-multi", json=body).json()["results"]}
    assert res["heart"]["status"] == "insufficient_data"   # no cardiology inputs given -> no silent prediction
    for k in ["diabetes", "ckd", "copd", "stroke"]:
        assert res[k]["status"] == "ok", res[k]
    assert res["copd"]["inputs"][0]["value"] == "55–59"     # age 58 mapped to BRFSS age group


def test_metrics_are_real(client):
    m = client.get("/api/metrics").json()["metrics"]
    for key, v in m.items():
        cm = v["test"]["confusion_matrix"]
        assert sum(cm.values()) == v["test"]["n"]
        assert v["test"]["n"] == v["class_distribution"]["test"]["negative"] + v["class_distribution"]["test"]["positive"]


def test_risk_direction_stroke(client):
    lo = client.post("/api/predict/stroke", json={"features": dict(SAMPLES["stroke"], age=30, hypertension="No", heart_disease="No", avg_glucose_level=85)}).json()
    hi = client.post("/api/predict/stroke", json={"features": dict(SAMPLES["stroke"], age=80, hypertension="Yes", heart_disease="Yes")}).json()
    assert hi["probability"] > lo["probability"]
