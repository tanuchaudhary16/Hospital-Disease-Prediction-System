# CareSignal — Healthcare Risk Analytics

Research prototype that estimates **30-day hospital readmission** and the risk of **diabetes, heart disease,
chronic kidney disease (CKD), COPD and stroke**. Each prediction has its own model, trained on its own public
dataset, with SHAP explanations and a printable Patient Risk Report.

> **Not a medical device.** Outputs are statistical estimates, not diagnoses, and must not be used for clinical decisions.

## Stack
- **Backend:** FastAPI · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · SHAP (`backend/`)
- **Frontend:** React 18 · Vite · Recharts (`frontend/`)

## Datasets (bundled in `data/raw/`, details in `data/SOURCES.md`)
| Prediction | Dataset | Records |
|---|---|---|
| 30-day readmission | UCI Diabetes 130-US Hospitals 1999–2008 | 99,340 encounters |
| Diabetes | Pima Indians Diabetes Database (NIDDK) | 768 |
| Heart disease | UCI Heart Disease — Cleveland | 303 |
| CKD | UCI Chronic Kidney Disease | 400 |
| Stroke | Kaggle Stroke Prediction Dataset | 5,109 |
| COPD | CDC BRFSS 2022 (Kaggle extract) | 210,084 |

## Requirements
- Python **3.10 – 3.13** (64-bit)
- Node.js **18 or newer**

## Run (Windows, VS Code terminal — PowerShell)

Backend (terminal 1, from the project folder):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
cd backend
uvicorn app.main:app --reload --port 8000
```

Frontend (terminal 2, from the project folder):
```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** (API docs: http://127.0.0.1:8000/docs).

On later runs, skip the `venv`/`pip install`/`npm install` steps: activate `.\.venv\Scripts\Activate.ps1`, then start both servers.

## Models
Trained models are saved in `models/` (`<task>.joblib` + `<task>_metrics.json`). If any model file is missing
or cannot be loaded, the backend retrains it automatically from `data/raw/` at startup (about 1 minute for all six;
the sidebar shows progress). To retrain manually:
```powershell
cd backend
python -m ml.train              # all tasks
python -m ml.train stroke ckd   # selected tasks
```

Pipeline per task: dataset-specific cleaning → 70/15/15 split (stratified; grouped by patient for readmission) →
imputation, scaling and one-hot encoding fitted on training data → SMOTE on training data only (imbalanced tasks) →
XGBoost with monotonic constraints for established risk factors → sigmoid calibration and threshold selection on
validation → metrics on the untouched test set.

## Tests
```powershell
cd backend
python -m pytest
```

## Key API endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Model status |
| GET | `/api/tasks` | Feature specifications for every prediction |
| POST | `/api/predict/{task}` | One prediction (`readmission`, `diabetes`, `heart`, `ckd`, `stroke`, `copd`) |
| POST | `/api/predict-multi` | Several disease models from one patient profile |
| GET | `/api/metrics` | Test-set metrics, curves, confusion matrices, SHAP importance |
| GET | `/api/info` | Dataset sources, features, model details |

## Project layout
```
backend/app/     FastAPI app (routes, validation, prediction, SHAP)
backend/ml/      tasks.py (datasets + feature specs), train.py, download_datasets.py
backend/tests/   pytest suite
frontend/src/    React pages and components
data/raw/        Bundled public datasets
models/          Trained model artifacts and metrics
```
