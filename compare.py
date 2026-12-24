"""Compare the trained ML models with simple point-based screening scores on the same held-out data."""
import json
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from train import load_diabetes, load_heart


def ada_like(d):
    """Simplified ADA-style diabetes risk points using only variables available in the dataset."""
    age = (d.Age >= 6).astype(int) + (d.Age >= 8) + (d.Age >= 10)  # ~40s, 50s, 60+
    bmi = (d.BMI >= 25).astype(int) + (d.BMI >= 30) + (d.BMI >= 40)
    return age + (d.Sex == 1) + d.HighBP + (d.PhysActivity == 0) + bmi


def heart_points(d):
    """Simplified heart-risk points (educational, not the full Framingham equation)."""
    chol = d.totChol.fillna(d.totChol.median())
    sbp = (d.sysBP >= 120).astype(int) + (d.sysBP >= 140) + (d.sysBP >= 160)
    age = (d.age >= 40).astype(int) + (d.age >= 55) + (d.age >= 65)
    bmi = (d.BMI.fillna(d.BMI.median()) >= 25).astype(int) + (d.BMI.fillna(d.BMI.median()) >= 30)
    return age + d.male + sbp + 3 * d.currentSmoker + bmi + 2 * d.diabetes + 2 * (chol >= 240)


out = {}
for name, loader, score in (("diabetes", load_diabetes, ada_like), ("heart", load_heart, heart_points)):
    X, y = loader()
    _, Xte, _, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    b = joblib.load(f"models/{name}.joblib")
    out[name] = {"ml_model": b["model_name"],
                 "ml_auc": round(roc_auc_score(yte, b["model"].predict_proba(Xte)[:, 1]), 3),
                 "point_score_auc": round(roc_auc_score(yte, score(Xte)), 3)}
print(pd.DataFrame(out).T.to_string())
json.dump(out, open("models/comparison.json", "w"), indent=2)
