"""Train and compare models for diabetes and heart-disease risk.
Usage: python train.py   (datasets must be in ./data, see README)"""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

DATA, OUT = Path("data"), Path("models")
OUT.mkdir(exist_ok=True)


def load_diabetes():
    df = pd.read_csv(DATA / "diabetes_health_indicators.csv")
    feats = ["HighBP", "HighChol", "BMI", "Smoker", "PhysActivity", "Fruits",
             "Veggies", "HvyAlcoholConsump", "Sex", "Age"]
    # Works with the binary file (Diabetes_binary) or the 3-class file (Diabetes_012: 2 = diabetes)
    y = df["Diabetes_binary"] if "Diabetes_binary" in df else (df["Diabetes_012"] == 2)
    return df[feats], y.astype(int)


def load_heart():
    df = pd.read_csv(DATA / "framingham.csv")
    feats = ["male", "age", "currentSmoker", "BPMeds", "diabetes", "totChol", "sysBP", "BMI"]
    df = df.dropna(subset=["TenYearCHD"])
    return df[feats], df["TenYearCHD"].astype(int)


def candidates():
    m = {
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=150, max_depth=12,
                                                              min_samples_leaf=20, n_jobs=-1,
                                                              random_state=0)),
    }
    if XGBClassifier:
        m["xgboost"] = make_pipeline(SimpleImputer(strategy="median"),
                                     XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.08,
                                                   eval_metric="logloss", n_jobs=-1))
    return m


def run(name, X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    base = float(ytr.mean())
    results, best = {}, (None, -1, None)
    for mname, model in candidates().items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        pred = (p >= base).astype(int)  # threshold at the base rate: flags above-average risk
        r = {"roc_auc": roc_auc_score(yte, p), "recall": recall_score(yte, pred),
             "precision": precision_score(yte, pred), "f1": f1_score(yte, pred)}
        results[mname] = {k: round(v, 3) for k, v in r.items()}
        if r["roc_auc"] > best[1]:
            best = (mname, r["roc_auc"], model)
    print(f"\n== {name} (base rate {base:.3f}) ==")
    print(pd.DataFrame(results).T.to_string())
    print("Best model:", best[0])
    joblib.dump({"model": best[2], "model_name": best[0], "features": list(X.columns),
                 "base_rate": base, "background": Xtr.sample(100, random_state=0)},
                OUT / f"{name}.joblib")
    (OUT / f"{name}_metrics.json").write_text(json.dumps({"best": best[0], "results": results}, indent=2))


if __name__ == "__main__":
    run("diabetes", *load_diabetes())
    run("heart", *load_heart())
