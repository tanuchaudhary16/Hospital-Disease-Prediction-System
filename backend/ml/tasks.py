"""Task registry: datasets, cleaning, clinically relevant feature specifications.

Each prediction task has its own public dataset and its own feature set. The
feature specifications defined here drive training, API validation and the
frontend input forms, so the three always stay consistent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"

YES_NO = [{"value": "No", "label": "No"}, {"value": "Yes", "label": "Yes"}]
SEX = [{"value": "Female", "label": "Female"}, {"value": "Male", "label": "Male"}]


def num(name, label, lo, hi, *, unit="", required=True, step=1, help="", common=None):
    return {
        "name": name, "label": label, "type": "number", "min": lo, "max": hi,
        "step": step, "unit": unit, "required": required, "help": help, "common": common,
    }


def cat(name, label, options, *, required=True, help="", common=None):
    opts = [o if isinstance(o, dict) else {"value": o, "label": o} for o in options]
    return {
        "name": name, "label": label, "type": "category", "options": opts,
        "required": required, "help": help, "common": common,
    }


@dataclass
class Task:
    key: str
    name: str
    short: str
    target_description: str
    dataset_name: str
    dataset_source: str
    dataset_citation: str
    dataset_license: str
    dataset_files: list[str]
    population_note: str
    feature_rationale: str
    features: list[dict]
    loader: Callable[[], tuple[pd.DataFrame, pd.Series, pd.Series | None]]
    use_smote: bool
    xgb_params: dict = field(default_factory=dict)
    # Established risk directions enforced as XGBoost monotonic constraints:
    # +1 = higher value (or 'Yes') can only increase the score, -1 = only decrease.
    monotone: dict = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)

    @property
    def feature_names(self) -> list[str]:
        return [f["name"] for f in self.features]

    @property
    def numeric(self) -> list[str]:
        return [f["name"] for f in self.features if f["type"] == "number"]

    @property
    def categorical(self) -> list[str]:
        return [f["name"] for f in self.features if f["type"] == "category"]

    def public_spec(self) -> dict:
        return {
            "key": self.key, "name": self.name, "short": self.short,
            "target": self.target_description, "features": self.features,
            "population_note": self.population_note,
        }


# --------------------------------------------------------------------------- #
# 30-day readmission — UCI Diabetes 130-US Hospitals (1999–2008)
# --------------------------------------------------------------------------- #
AGE_BRACKETS = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]


def _icd9_group(code) -> str:
    if not isinstance(code, str) or code in ("", "?"):
        return "Other"
    if code.startswith(("V", "E")):
        return "Other"
    try:
        v = float(code)
    except ValueError:
        return "Other"
    if 390 <= v <= 459 or int(v) == 785:
        return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786:
        return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def _admission_type(i: int) -> str:
    return {1: "Emergency", 2: "Urgent", 3: "Elective"}.get(int(i), "Other/Unknown")


def _discharge(i: int) -> str:
    i = int(i)
    if i == 1:
        return "Home"
    if i in (6, 8):
        return "Home with health service"
    if i in (2, 3, 4, 5, 10, 15, 22, 23, 24, 27, 28, 29, 30):
        return "Transferred to another facility"
    if i == 7:
        return "Left against medical advice"
    return "Other/Unknown"


def _admission_source(i: int) -> str:
    i = int(i)
    if i == 7:
        return "Emergency room"
    if i in (1, 2, 3):
        return "Referral"
    if i in (4, 5, 6, 10, 18, 22, 25, 26):
        return "Transfer from another facility"
    return "Other/Unknown"


def load_readmission():
    df = pd.read_csv(
        RAW_DIR / "readmission" / "diabetic_data.csv",
        keep_default_na=False, na_values=["?"], low_memory=False,
    )
    # Exclude encounters ending in death or hospice: readmission is impossible
    # or not meaningful for them (as in Strack et al., 2014).
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    df = df[df["gender"].isin(["Male", "Female"])]
    X = pd.DataFrame({
        "age": df["age"],
        "gender": df["gender"],
        "admission_type": df["admission_type_id"].map(_admission_type),
        "discharge_disposition": df["discharge_disposition_id"].map(_discharge),
        "admission_source": df["admission_source_id"].map(_admission_source),
        "time_in_hospital": df["time_in_hospital"],
        "num_lab_procedures": df["num_lab_procedures"],
        "num_procedures": df["num_procedures"],
        "num_medications": df["num_medications"],
        "number_outpatient": df["number_outpatient"],
        "number_emergency": df["number_emergency"],
        "number_inpatient": df["number_inpatient"],
        "number_diagnoses": df["number_diagnoses"],
        "primary_diagnosis": df["diag_1"].map(_icd9_group),
        "A1Cresult": df["A1Cresult"].replace({"None": "Not measured"}),
        "max_glu_serum": df["max_glu_serum"].replace({"None": "Not measured"}),
        "insulin": df["insulin"],
        "medication_change": df["change"].map({"Ch": "Yes", "No": "No"}),
        "diabetes_medication": df["diabetesMed"],
    }).reset_index(drop=True)
    y = (df["readmitted"] == "<30").astype(int).reset_index(drop=True)
    groups = df["patient_nbr"].reset_index(drop=True)
    return X, y, groups


READMISSION = Task(
    key="readmission",
    name="30-Day Hospital Readmission",
    short="Readmission",
    target_description="Readmitted to hospital within 30 days of discharge (readmitted == '<30').",
    dataset_name="Diabetes 130-US Hospitals for Years 1999–2008",
    dataset_source="UCI Machine Learning Repository, dataset #296 — https://archive.ics.uci.edu/dataset/296",
    dataset_citation=(
        "B. Strack, J. P. DeShazo, C. Gennings, J. L. Olmo, S. Ventura, K. J. Cios, J. N. Clore, "
        "\"Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical "
        "Database Patient Records,\" BioMed Research International, vol. 2014, Article ID 781670, 2014."
    ),
    dataset_license="CC BY 4.0 (UCI Machine Learning Repository)",
    dataset_files=["data/raw/readmission/diabetic_data.csv", "data/raw/readmission/IDs_mapping.csv"],
    population_note=(
        "Inpatient encounters of patients with diabetes at 130 US hospitals, 1999–2008. "
        "Encounters ending in death or hospice are excluded."
    ),
    feature_rationale=(
        "Hospital-utilisation and encounter features used in the original study: length of stay, "
        "number of lab tests, procedures, medications and diagnoses, prior outpatient/emergency/"
        "inpatient visits, admission type and source, discharge disposition, primary diagnosis "
        "group (ICD-9), HbA1c and glucose test results, insulin and diabetes-medication changes. "
        "Weight, payer code and medical specialty were dropped (40–97% missing); race was not used."
    ),
    features=[
        cat("age", "Age group (years)", [{"value": b, "label": b.replace("[", "").replace(")", "").replace("-", "–")} for b in AGE_BRACKETS]),
        cat("gender", "Sex", SEX),
        cat("admission_type", "Admission type", ["Emergency", "Urgent", "Elective", "Other/Unknown"]),
        cat("admission_source", "Admission source", ["Emergency room", "Referral", "Transfer from another facility", "Other/Unknown"]),
        cat("discharge_disposition", "Discharge disposition", ["Home", "Home with health service", "Transferred to another facility", "Left against medical advice", "Other/Unknown"]),
        num("time_in_hospital", "Length of stay", 1, 14, unit="days"),
        num("num_lab_procedures", "Lab tests during encounter", 1, 132),
        num("num_procedures", "Procedures (non-lab) during encounter", 0, 6),
        num("num_medications", "Distinct medications administered", 1, 81),
        num("number_diagnoses", "Number of diagnoses recorded", 1, 16),
        num("number_outpatient", "Outpatient visits in prior year", 0, 42),
        num("number_emergency", "Emergency visits in prior year", 0, 76),
        num("number_inpatient", "Inpatient admissions in prior year", 0, 21),
        cat("primary_diagnosis", "Primary diagnosis group (ICD-9)", ["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury", "Musculoskeletal", "Genitourinary", "Neoplasms", "Other"]),
        cat("A1Cresult", "HbA1c test result", ["Not measured", "Norm", ">7", ">8"], help="'>7' and '>8' are percentages."),
        cat("max_glu_serum", "Max serum glucose test", ["Not measured", "Norm", ">200", ">300"], help="mg/dL"),
        cat("insulin", "Insulin during encounter", ["No", "Steady", "Up", "Down"]),
        cat("medication_change", "Diabetes medication changed", YES_NO),
        cat("diabetes_medication", "Diabetes medication prescribed", YES_NO),
    ],
    loader=load_readmission,
    monotone={"number_inpatient": 1, "number_emergency": 1},
    use_smote=True,
    xgb_params={"n_estimators": 400, "max_depth": 5, "learning_rate": 0.05},
    limitations=[
        "Data are from 1999–2008 US hospitals; care patterns have changed since.",
        "Only patients with diabetes are included.",
        "30-day readmission is hard to predict from administrative data; expect modest ROC-AUC.",
    ],
)

# --------------------------------------------------------------------------- #
# Diabetes — Pima Indians Diabetes Database (NIDDK)
# --------------------------------------------------------------------------- #
PIMA_COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
             "DiabetesPedigreeFunction", "Age", "Outcome"]


def load_diabetes():
    df = pd.read_csv(RAW_DIR / "diabetes" / "pima-indians-diabetes.data.csv", header=None, names=PIMA_COLS)
    # Zero is physiologically impossible for these measurements: it encodes "not recorded".
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df.loc[df[c] == 0, c] = np.nan
    return df[PIMA_COLS[:-1]], df["Outcome"].astype(int), None


DIABETES = Task(
    key="diabetes",
    name="Diabetes Risk",
    short="Diabetes",
    target_description="Diabetes diagnosed (WHO criteria) within five years of the examination (Outcome = 1).",
    dataset_name="Pima Indians Diabetes Database",
    dataset_source=(
        "National Institute of Diabetes and Digestive and Kidney Diseases; distributed via the UCI "
        "Machine Learning Repository and Kaggle (uciml/pima-indians-diabetes-database)"
    ),
    dataset_citation=(
        "J. W. Smith, J. E. Everhart, W. C. Dickson, W. C. Knowler, R. S. Johannes, \"Using the ADAP "
        "learning algorithm to forecast the onset of diabetes mellitus,\" Proc. Symposium on Computer "
        "Applications in Medical Care, pp. 261–265, 1988."
    ),
    dataset_license="Public domain / CC0 (as distributed on Kaggle)",
    dataset_files=["data/raw/diabetes/pima-indians-diabetes.data.csv"],
    population_note="Females aged 21 or older of Pima Indian heritage (Arizona, USA). Results may not transfer to other populations.",
    feature_rationale=(
        "All eight clinical measurements in the dataset are standard diabetes risk factors: 2-hour "
        "OGTT plasma glucose, BMI, age, diastolic blood pressure, triceps skinfold, 2-hour serum "
        "insulin, number of pregnancies and a diabetes pedigree (family history) score. Zero values "
        "for glucose, blood pressure, skinfold, insulin and BMI are treated as missing."
    ),
    features=[
        num("Glucose", "Plasma glucose, 2-h oral glucose tolerance test", 40, 300, unit="mg/dL"),
        num("BMI", "Body mass index", 12, 70, unit="kg/m²", step=0.1, common="bmi"),
        num("Age", "Age", 21, 100, unit="years", common="age"),
        num("BloodPressure", "Diastolic blood pressure", 30, 140, unit="mmHg"),
        num("Pregnancies", "Number of pregnancies", 0, 20),
        num("DiabetesPedigreeFunction", "Diabetes pedigree function (family history score)", 0.05, 2.5, step=0.001, required=False,
            help="Score from the dataset's family-history formula; leave empty if unknown."),
        num("SkinThickness", "Triceps skinfold thickness", 5, 100, unit="mm", required=False),
        num("Insulin", "2-hour serum insulin", 10, 900, unit="µU/mL", required=False),
    ],
    loader=load_diabetes,
    monotone={"Glucose": 1, "BMI": 1, "DiabetesPedigreeFunction": 1},
    use_smote=True,
    xgb_params={"n_estimators": 250, "max_depth": 3, "learning_rate": 0.05},
    limitations=[
        "Small dataset (768 women); wide uncertainty in metrics.",
        "Women of Pima Indian heritage only — do not generalise to other groups.",
    ],
)

# --------------------------------------------------------------------------- #
# Heart disease — UCI Heart Disease (Cleveland)
# --------------------------------------------------------------------------- #
HEART_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
              "oldpeak", "slope", "ca", "thal", "num"]


def load_heart():
    df = pd.read_csv(RAW_DIR / "heart" / "processed.cleveland.data", header=None, names=HEART_COLS, na_values="?")
    X = pd.DataFrame({
        "age": df["age"],
        "sex": df["sex"].map({1.0: "Male", 0.0: "Female"}),
        "cp": df["cp"].map({1.0: "Typical angina", 2.0: "Atypical angina", 3.0: "Non-anginal pain", 4.0: "Asymptomatic"}),
        "trestbps": df["trestbps"],
        "chol": df["chol"],
        "fbs": df["fbs"].map({1.0: "Yes", 0.0: "No"}),
        "restecg": df["restecg"].map({0.0: "Normal", 1.0: "ST-T wave abnormality", 2.0: "Left ventricular hypertrophy"}),
        "thalach": df["thalach"],
        "exang": df["exang"].map({1.0: "Yes", 0.0: "No"}),
        "oldpeak": df["oldpeak"],
        "slope": df["slope"].map({1.0: "Upsloping", 2.0: "Flat", 3.0: "Downsloping"}),
        "ca": df["ca"],
        "thal": df["thal"].map({3.0: "Normal", 6.0: "Fixed defect", 7.0: "Reversible defect"}),
    })
    y = (df["num"] > 0).astype(int)
    return X, y, None


HEART = Task(
    key="heart",
    name="Heart Disease Risk",
    short="Heart",
    target_description="Angiographic coronary artery disease: >50% diameter narrowing in any major vessel (num > 0).",
    dataset_name="UCI Heart Disease — Cleveland Clinic Foundation (processed.cleveland.data)",
    dataset_source="UCI Machine Learning Repository, dataset #45 — https://archive.ics.uci.edu/dataset/45",
    dataset_citation=(
        "A. Janosi, W. Steinbrunn, M. Pfisterer, R. Detrano, \"Heart Disease,\" UCI Machine Learning "
        "Repository, 1989. R. Detrano et al., \"International application of a new probability algorithm "
        "for the diagnosis of coronary artery disease,\" Am. J. Cardiology, 64(5):304–310, 1989."
    ),
    dataset_license="CC BY 4.0 (UCI Machine Learning Repository)",
    dataset_files=["data/raw/heart/processed.cleveland.data"],
    population_note="303 patients referred for coronary angiography at the Cleveland Clinic (1980s).",
    feature_rationale=(
        "The 13 standard cardiovascular attributes used in the published Cleveland studies: age, sex, "
        "chest-pain type, resting blood pressure, serum cholesterol, fasting blood sugar, resting ECG, "
        "maximum heart rate, exercise-induced angina, ST depression and slope, number of major vessels "
        "on fluoroscopy and thallium stress-test result."
    ),
    features=[
        num("age", "Age", 20, 100, unit="years", common="age"),
        cat("sex", "Sex", SEX, common="sex"),
        cat("cp", "Chest pain type", ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"]),
        num("trestbps", "Resting systolic blood pressure", 80, 220, unit="mmHg"),
        num("chol", "Serum cholesterol", 100, 600, unit="mg/dL"),
        cat("fbs", "Fasting blood sugar > 120 mg/dL", YES_NO),
        cat("restecg", "Resting ECG", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"]),
        num("thalach", "Maximum heart rate achieved (exercise test)", 60, 220, unit="bpm"),
        cat("exang", "Exercise-induced angina", YES_NO),
        num("oldpeak", "ST depression induced by exercise", 0, 7, unit="mm", step=0.1),
        cat("slope", "Slope of peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"]),
        num("ca", "Major vessels coloured by fluoroscopy", 0, 3, required=False),
        cat("thal", "Thallium stress test", ["Normal", "Fixed defect", "Reversible defect"], required=False),
    ],
    loader=load_heart,
    monotone={"age": 1, "oldpeak": 1, "ca": 1, "thalach": -1, "exang": 1},
    use_smote=False,
    xgb_params={"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05},
    limitations=[
        "Very small dataset (303 patients); test-set metrics have wide confidence intervals.",
        "Requires exercise-test and angiography-related inputs that are not routine.",
    ],
)

# --------------------------------------------------------------------------- #
# Chronic kidney disease — UCI Chronic Kidney Disease
# --------------------------------------------------------------------------- #


def load_ckd():
    df = pd.read_csv(RAW_DIR / "ckd" / "chronic_kidney_disease.csv", na_values=["?", "\t?", ""])
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan})
    yn = {"yes": "Yes", "no": "No"}
    X = pd.DataFrame({
        "age": df["age"], "bp": df["bp"], "sc": df["sc"], "bu": df["bu"], "hemo": df["hemo"],
        "htn": df["htn"].map(yn), "dm": df["dm"].map(yn),
        "sg": df["sg"], "al": df["al"], "su": df["su"], "bgr": df["bgr"],
        "sod": df["sod"], "pot": df["pot"], "pcv": pd.to_numeric(df["pcv"], errors="coerce"),
        "wbcc": pd.to_numeric(df["wbcc"], errors="coerce"), "rbcc": pd.to_numeric(df["rbcc"], errors="coerce"),
        "rbc": df["rbc"].map({"normal": "Normal", "abnormal": "Abnormal"}),
        "pc": df["pc"].map({"normal": "Normal", "abnormal": "Abnormal"}),
        "cad": df["cad"].map(yn), "appet": df["appet"].map({"good": "Good", "poor": "Poor"}),
        "pe": df["pe"].map(yn), "ane": df["ane"].map(yn),
    })
    y = (df["class"].str.strip() == "ckd").astype(int)
    return X, y, None


CKD = Task(
    key="ckd",
    name="Chronic Kidney Disease Risk",
    short="CKD",
    target_description="Chronic kidney disease present (class = 'ckd').",
    dataset_name="Chronic Kidney Disease",
    dataset_source="UCI Machine Learning Repository, dataset #336 — https://archive.ics.uci.edu/dataset/336",
    dataset_citation="L. Rubini, P. Soundarapandian, P. Eswaran, \"Chronic Kidney Disease,\" UCI Machine Learning Repository, 2015 (Apollo Hospitals, Karaikudi, India).",
    dataset_license="CC BY 4.0 (UCI Machine Learning Repository)",
    dataset_files=["data/raw/ckd/chronic_kidney_disease.csv"],
    population_note="400 patients from Apollo Hospitals, Tamil Nadu, India (about 2 months of records).",
    feature_rationale=(
        "Renal function and related markers recorded in the dataset: serum creatinine, blood urea, "
        "haemoglobin, packed cell volume, urine specific gravity, albumin and sugar, blood glucose, "
        "sodium, potassium, blood cell counts, hypertension, diabetes, coronary artery disease, "
        "appetite, pedal oedema and anaemia. Bacteria and pus-cell clumps (rarely present) were omitted."
    ),
    features=[
        num("age", "Age", 2, 100, unit="years", common="age"),
        num("bp", "Diastolic blood pressure", 40, 180, unit="mmHg"),
        num("sc", "Serum creatinine", 0.3, 80, unit="mg/dL", step=0.1),
        num("bu", "Blood urea", 1.5, 400, unit="mg/dL", step=0.1),
        num("hemo", "Haemoglobin", 3, 20, unit="g/dL", step=0.1),
        cat("htn", "Hypertension", YES_NO, common="hypertension"),
        cat("dm", "Diabetes mellitus", YES_NO, common="diabetes"),
        num("sg", "Urine specific gravity", 1.005, 1.025, step=0.005, required=False),
        num("al", "Urine albumin (dipstick 0–5)", 0, 5, required=False),
        num("su", "Urine sugar (dipstick 0–5)", 0, 5, required=False),
        num("bgr", "Random blood glucose", 20, 500, unit="mg/dL", required=False),
        num("sod", "Serum sodium", 100, 170, unit="mEq/L", required=False),
        num("pot", "Serum potassium", 2, 10, unit="mEq/L", step=0.1, required=False),
        num("pcv", "Packed cell volume", 9, 60, unit="%", required=False),
        num("wbcc", "White blood cell count", 2000, 30000, unit="cells/µL", step=100, required=False),
        num("rbcc", "Red blood cell count", 2, 8, unit="millions/µL", step=0.1, required=False),
        cat("rbc", "Urine red blood cells", ["Normal", "Abnormal"], required=False),
        cat("pc", "Urine pus cells", ["Normal", "Abnormal"], required=False),
        cat("cad", "Coronary artery disease", YES_NO, required=False),
        cat("appet", "Appetite", ["Good", "Poor"], required=False),
        cat("pe", "Pedal oedema", YES_NO, required=False),
        cat("ane", "Anaemia", YES_NO, required=False),
    ],
    loader=load_ckd,
    monotone={"sc": 1, "bu": 1, "hemo": -1, "htn": 1, "dm": 1},
    use_smote=False,
    xgb_params={"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05},
    limitations=[
        "Only 400 records from a single hospital; near-perfect test scores are typical for this dataset and do not imply real-world performance.",
        "Many laboratory values are missing in the source data and are imputed.",
    ],
)

# --------------------------------------------------------------------------- #
# Stroke — Kaggle Stroke Prediction Dataset (fedesoriano)
# --------------------------------------------------------------------------- #


def load_stroke():
    df = pd.read_csv(RAW_DIR / "stroke" / "healthcare-dataset-stroke-data.csv", na_values=["N/A"])
    df = df[df["gender"].isin(["Male", "Female"])]
    yn = {1: "Yes", 0: "No"}
    X = pd.DataFrame({
        "age": df["age"], "gender": df["gender"],
        "hypertension": df["hypertension"].map(yn), "heart_disease": df["heart_disease"].map(yn),
        "avg_glucose_level": df["avg_glucose_level"], "bmi": df["bmi"],
        "smoking_status": df["smoking_status"],
    }).reset_index(drop=True)
    return X, df["stroke"].astype(int).reset_index(drop=True), None


STROKE = Task(
    key="stroke",
    name="Stroke Risk",
    short="Stroke",
    target_description="History of stroke (stroke = 1).",
    dataset_name="Stroke Prediction Dataset",
    dataset_source="Kaggle — https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset",
    dataset_citation="fedesoriano, \"Stroke Prediction Dataset,\" Kaggle, 2021.",
    dataset_license="Data files © original authors; released on Kaggle for research/education (confidential source)",
    dataset_files=["data/raw/stroke/healthcare-dataset-stroke-data.csv"],
    population_note="5,110 patient records (source not disclosed by the publisher); 1 record with gender 'Other' excluded.",
    feature_rationale=(
        "Established stroke risk factors present in the dataset: age, sex, hypertension, heart disease, "
        "average blood glucose, BMI and smoking status. Marital status, work type and residence type "
        "were excluded because they act as proxies for age rather than clinical risk factors."
    ),
    features=[
        num("age", "Age", 1, 100, unit="years", common="age"),
        cat("gender", "Sex", SEX, common="sex"),
        cat("hypertension", "Hypertension", YES_NO, common="hypertension"),
        cat("heart_disease", "Heart disease", YES_NO, common="heart_disease"),
        num("avg_glucose_level", "Average blood glucose", 50, 300, unit="mg/dL", step=0.1),
        cat("smoking_status", "Smoking status", [
            {"value": "never smoked", "label": "Never smoked"}, {"value": "formerly smoked", "label": "Formerly smoked"},
            {"value": "smokes", "label": "Currently smokes"}, {"value": "Unknown", "label": "Unknown"}], common="smoking"),
        num("bmi", "Body mass index", 10, 70, unit="kg/m²", step=0.1, required=False, common="bmi"),
    ],
    loader=load_stroke,
    monotone={"age": 1, "avg_glucose_level": 1, "hypertension": 1, "heart_disease": 1},
    use_smote=True,
    xgb_params={"n_estimators": 250, "max_depth": 3, "learning_rate": 0.05},
    limitations=[
        "Only 249 stroke cases (4.9%); precision for the positive class is low.",
        "The data publisher does not disclose the clinical source.",
        "The label records stroke history, so the model estimates association, not future risk.",
    ],
)

# --------------------------------------------------------------------------- #
# COPD — CDC BRFSS 2022 (via Kaggle "Indicators of Heart Disease (2022 UPDATE)")
# --------------------------------------------------------------------------- #
AGE_CATS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64",
            "65-69", "70-74", "75-79", "80+"]
GEN_HEALTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]


def load_copd():
    df = pd.read_csv(RAW_DIR / "copd" / "brfss2022_copd_subset.csv")
    y = (df.pop("HasCOPD") == "Yes").astype(int)
    return df, y, None


COPD = Task(
    key="copd",
    name="COPD Risk",
    short="COPD",
    target_description="Respondent has ever been told by a health professional that they have COPD, emphysema or chronic bronchitis.",
    dataset_name="CDC Behavioral Risk Factor Surveillance System (BRFSS) 2022 — key health indicators extract",
    dataset_source=(
        "Centers for Disease Control and Prevention, BRFSS 2022 (https://www.cdc.gov/brfss/annual_data/annual_2022.html); "
        "cleaned extract by K. Pytlak on Kaggle (kamilpytlak/personal-key-indicators-of-heart-disease); "
        "210,084-respondent version redistributed at github.com/Sebonti-Mahnaz/heart-disease-powerbi-analysis"
    ),
    dataset_citation=(
        "Centers for Disease Control and Prevention, \"Behavioral Risk Factor Surveillance System Survey Data, 2022,\" "
        "U.S. Department of Health and Human Services. K. Pytlak, \"Indicators of Heart Disease (2022 UPDATE),\" Kaggle, 2023."
    ),
    dataset_license="BRFSS: US government public-domain data. Kaggle extract: CC0.",
    dataset_files=["data/raw/copd/brfss2022_copd_subset.csv"],
    population_note="US adults (18+) responding to the 2022 BRFSS telephone survey; all variables are self-reported.",
    feature_rationale=(
        "Respiratory and smoking-related indicators available in BRFSS: smoking status, age, sex, BMI, "
        "asthma history, self-rated general health, days of poor physical health, difficulty walking, "
        "physical activity, and history of heart attack and angina (common COPD comorbidities). "
        "Spirometry is not available in this survey, so the label is self-reported diagnosis."
    ),
    features=[
        cat("AgeCategory", "Age group (years)", [{"value": a, "label": a.replace("-", "–")} for a in AGE_CATS], common="age_category"),
        cat("Sex", "Sex", SEX, common="sex"),
        cat("SmokerStatus", "Smoking status", [
            {"value": "Nonsmoker", "label": "Never smoked"}, {"value": "Former smoker", "label": "Former smoker"},
            {"value": "Smoker", "label": "Current smoker"}], common="smoking"),
        num("BMI", "Body mass index", 12, 80, unit="kg/m²", step=0.1, common="bmi"),
        cat("HasAsthma", "Ever diagnosed with asthma", YES_NO),
        cat("GeneralHealth", "Self-rated general health", GEN_HEALTH),
        num("PhysicalHealthDays", "Days of poor physical health (past 30)", 0, 30),
        cat("DifficultyWalking", "Serious difficulty walking or climbing stairs", YES_NO),
        cat("PhysicalActivities", "Any physical activity in past 30 days", YES_NO),
        cat("HadHeartAttack", "Ever had a heart attack", YES_NO),
        cat("HasAngina", "Ever had angina / coronary heart disease", YES_NO),
    ],
    loader=load_copd,
    monotone={"HasAsthma": 1, "DifficultyWalking": 1, "PhysicalHealthDays": 1},
    use_smote=True,
    xgb_params={"n_estimators": 300, "max_depth": 5, "learning_rate": 0.08},
    limitations=[
        "Self-reported survey data; no spirometry. Underdiagnosed COPD is labelled negative.",
        "The redistributed extract is a 210,084-respondent subset of the BRFSS 2022 cleaned data.",
    ],
)

TASKS: dict[str, Task] = {t.key: t for t in [READMISSION, DIABETES, HEART, CKD, STROKE, COPD]}
DISEASE_KEYS = ["diabetes", "heart", "ckd", "copd", "stroke"]

# --------------------------------------------------------------------------- #
# Shared patient profile used by the multi-disease page
# --------------------------------------------------------------------------- #
COMMON_FIELDS = [
    num("age", "Age", 1, 100, unit="years"),
    cat("sex", "Sex", SEX),
    num("bmi", "Body mass index", 10, 80, unit="kg/m²", step=0.1, required=False),
    cat("smoking", "Smoking status", [
        {"value": "never", "label": "Never smoked"}, {"value": "former", "label": "Former smoker"},
        {"value": "current", "label": "Current smoker"}, {"value": "unknown", "label": "Unknown"}], required=False),
    cat("hypertension", "Hypertension", YES_NO, required=False),
    cat("diabetes", "Diabetes mellitus", YES_NO, required=False),
    cat("heart_disease", "Heart disease", YES_NO, required=False),
]


def _age_category(age: float) -> str | None:
    if age is None or age < 18:
        return None
    for c in AGE_CATS[:-1]:
        lo, hi = (int(x) for x in c.split("-"))
        if lo <= age <= hi:
            return c
    return "80+"


SMOKING_MAP = {
    "stroke": {"never": "never smoked", "former": "formerly smoked", "current": "smokes", "unknown": "Unknown"},
    "copd": {"never": "Nonsmoker", "former": "Former smoker", "current": "Smoker"},
}


def map_common_to_task(task_key: str, common: dict) -> dict:
    """Translate the shared profile into the task's native feature encoding."""
    task = TASKS[task_key]
    out: dict = {}
    for f in task.features:
        key = f.get("common")
        if not key:
            continue
        if key == "age_category":
            val = _age_category(common.get("age")) if common.get("age") is not None else None
        elif key == "smoking":
            raw = common.get("smoking")
            val = SMOKING_MAP.get(task_key, {}).get(raw) if raw else None
        else:
            val = common.get(key)
        if val is not None and val != "":
            out[f["name"]] = val
    return out
