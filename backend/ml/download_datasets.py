"""Re-download the six public datasets into data/raw and verify their checksums.

The datasets are already bundled with the project; run this only if a file is
missing or you want to re-fetch it:  python -m ml.download_datasets
Original sources and licences are listed in data/SOURCES.md.
"""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request

import pandas as pd

from ml.tasks import RAW_DIR

GH = "https://raw.githubusercontent.com"
FILES = {
    "readmission/diabetic_data.csv": (f"{GH}/swengzju/Predicting-Diabetes-Patient-Readmission/master/diabetic_data.csv",
                                      "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97"),
    "readmission/IDs_mapping.csv": (f"{GH}/swengzju/Predicting-Diabetes-Patient-Readmission/master/IDs_mapping.csv",
                                    "f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e"),
    "diabetes/pima-indians-diabetes.data.csv": (f"{GH}/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
                                                "6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af"),
    "heart/processed.cleveland.data": (f"{GH}/davidhintelmann/heart-disease/master/data.csv",
                                       "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"),
    "ckd/chronic_kidney_disease.csv": (f"{GH}/ParvN/Chronic-Kidney-Disease-Classification/master/ckd.csv",
                                       "dbc44321265b9d447280a126c6188b5feb0d856ce722baf9c0431e33477dbcdb"),
    "stroke/healthcare-dataset-stroke-data.csv": (f"{GH}/riciokzz/stroke-prediction/main/data/healthcare-dataset-stroke-data.csv",
                                                  "644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420"),
}
COPD_URL = f"{GH}/Sebonti-Mahnaz/heart-disease-powerbi-analysis/main/heartdataset.xlsx"
COPD_COLS = ["Sex", "AgeCategory", "SmokerStatus", "BMI", "HasAsthma", "GeneralHealth", "PhysicalHealthDays",
             "DifficultyWalking", "PhysicalActivities", "HadHeartAttack", "HasAngina", "HasCOPD"]


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - fixed public URLs
        return r.read()


def main(force: bool = False) -> None:
    for rel, (url, sha) in FILES.items():
        path = RAW_DIR / rel
        if path.exists() and not force:
            ok = hashlib.sha256(path.read_bytes()).hexdigest() == sha
            print(f"{'OK ' if ok else 'CHANGED'} {rel}")
            continue
        data = fetch(url)
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"Checksum mismatch for {rel} from {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"Downloaded {rel}")
    copd = RAW_DIR / "copd" / "brfss2022_copd_subset.csv"
    if force or not copd.exists():
        df = pd.read_excel(io.BytesIO(fetch(COPD_URL)))  # requires openpyxl
        copd.parent.mkdir(parents=True, exist_ok=True)
        df[COPD_COLS].to_csv(copd, index=False)
        print("Downloaded copd/brfss2022_copd_subset.csv")
    else:
        print("OK  copd/brfss2022_copd_subset.csv")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
