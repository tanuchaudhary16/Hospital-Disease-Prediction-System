# Dataset sources and attribution

All datasets are public. They are bundled in `data/raw/` so the project works offline.
`python -m ml.download_datasets` (run in `backend/`) re-fetches them and verifies SHA-256 checksums.

| Task | Dataset | Original source | Licence | Bundled file |
|---|---|---|---|---|
| 30-day readmission | Diabetes 130-US Hospitals for Years 1999–2008 (101,766 encounters) | UCI ML Repository #296 — https://archive.ics.uci.edu/dataset/296 | CC BY 4.0 | `raw/readmission/diabetic_data.csv`, `IDs_mapping.csv` |
| Diabetes | Pima Indians Diabetes Database (768 women) | NIDDK, via UCI / Kaggle `uciml/pima-indians-diabetes-database` | CC0 (Kaggle) | `raw/diabetes/pima-indians-diabetes.data.csv` |
| Heart disease | UCI Heart Disease — Cleveland (303 patients) | UCI ML Repository #45 — https://archive.ics.uci.edu/dataset/45 | CC BY 4.0 | `raw/heart/processed.cleveland.data` |
| Chronic kidney disease | Chronic Kidney Disease (400 patients) | UCI ML Repository #336 — https://archive.ics.uci.edu/dataset/336 | CC BY 4.0 | `raw/ckd/chronic_kidney_disease.csv` |
| Stroke | Stroke Prediction Dataset (5,110 records) | Kaggle `fedesoriano/stroke-prediction-dataset` | As published on Kaggle | `raw/stroke/healthcare-dataset-stroke-data.csv` |
| COPD | CDC BRFSS 2022 key health indicators (210,084 respondents) | CDC BRFSS 2022 → Kaggle `kamilpytlak/personal-key-indicators-of-heart-disease` (2022 update) | Public domain (CDC) / CC0 (Kaggle) | `raw/copd/brfss2022_copd_subset.csv` |

## Citations

- Strack B. et al. Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*, 2014, 781670.
- Smith J. W. et al. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc. Symp. Computer Applications in Medical Care*, 1988, 261–265.
- Janosi A., Steinbrunn W., Pfisterer M., Detrano R. Heart Disease. UCI ML Repository, 1989. Detrano R. et al. *Am. J. Cardiology* 64(5):304–310, 1989.
- Rubini L., Soundarapandian P., Eswaran P. Chronic Kidney Disease. UCI ML Repository, 2015.
- fedesoriano. Stroke Prediction Dataset. Kaggle, 2021.
- Centers for Disease Control and Prevention. Behavioral Risk Factor Surveillance System Survey Data, 2022. Pytlak K. Indicators of Heart Disease (2022 UPDATE). Kaggle, 2023.

## Notes on provenance

- Byte-identical copies were obtained from public GitHub mirrors of the original files (URLs in `backend/ml/download_datasets.py`). Row and class counts match the official releases (e.g. 101,766 encounters / 11,357 `<30` readmissions; 5,110 stroke records / 249 strokes; Cleveland 303 rows with `num` 0–4).
- The COPD file is a column subset (11 predictors + `HasCOPD`) of a 210,084-respondent redistribution of the Kaggle BRFSS 2022 extract. All values are self-reported survey answers.
- No synthetic data are used anywhere in training or prediction.
