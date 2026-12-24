"""Prediction, explanation and advice logic (shared by app.py and simple_server.py)."""
import os
from pathlib import Path
import joblib
import pandas as pd

try:
    import shap
except ImportError:  # falls back to a simple occlusion explanation
    shap = None

HERE = Path(__file__).parent
DEFAULTS = dict(systolic_bp=120, total_chol=None, smoker=False, active=True, fruits=True, veggies=True,
                heavy_alcohol=False, high_bp=False, high_chol=False, bp_meds=False, has_diabetes=False)
LABEL = {"HighBP": "High blood pressure", "HighChol": "High cholesterol", "BMI": "Body weight (BMI)",
         "Smoker": "Smoking", "PhysActivity": "Physical activity", "Fruits": "Fruit intake",
         "Veggies": "Vegetable intake", "HvyAlcoholConsump": "Heavy alcohol use", "Sex": "Sex", "Age": "Age",
         "male": "Sex", "age": "Age", "currentSmoker": "Smoking", "BPMeds": "Blood pressure medication",
         "diabetes": "Diabetes", "totChol": "Cholesterol level", "sysBP": "Blood pressure"}
SMOKE = "Quitting smoking is the biggest single change; ask your doctor about help to quit."
SALT = "Reduce salt, stay active, and check your blood pressure regularly."
CHOL = "Cut fried and processed food and get your cholesterol checked."
ADVICE = {"BMI": "Losing even 5% of body weight lowers risk; start by cutting sugary drinks and snacks.",
          "PhysActivity": "Aim for 30 minutes of brisk walking most days; start with 10 minutes after meals.",
          "Smoker": SMOKE, "currentSmoker": SMOKE, "HighBP": SALT, "sysBP": SALT,
          "Fruits": "Add a portion of fruit to your daily routine.",
          "Veggies": "Add vegetables to at least two meals a day.",
          "HvyAlcoholConsump": "Cut back on alcohol; fewer drinks per week helps blood sugar and blood pressure.",
          "HighChol": CHOL, "totChol": CHOL}

BUNDLES, _EXPL = {}, {}
for _k in ("diabetes", "heart"):
    _p = HERE / "models" / f"{_k}.joblib"
    if _p.exists():
        BUNDLES[_k] = joblib.load(_p)


def rows(p):
    bmi = p["weight_kg"] / (p["height_cm"] / 100) ** 2
    age_cat = min(13, max(1, (p["age"] - 20) // 5 + 1))  # BRFSS 5-year age bands
    chol = p["total_chol"] or 200
    return {
        "diabetes": [int(p["high_bp"] or p["systolic_bp"] >= 140), int(p["high_chol"] or chol >= 240), bmi,
                     int(p["smoker"]), int(p["active"]), int(p["fruits"]), int(p["veggies"]),
                     int(p["heavy_alcohol"]), int(p["male"]), age_cat],
        "heart": [int(p["male"]), p["age"], int(p["smoker"]), int(p["bp_meds"]), int(p["has_diabetes"]),
                  chol, p["systolic_bp"], bmi]}


def contributions(key, X):
    """How much each feature moves this person's risk. SHAP if installed, otherwise occlusion
    (replace one feature by the typical value and see how the probability changes)."""
    b = BUNDLES[key]
    m, feats, bg = b["model"], b["features"], b["background"]
    if shap:
        if key not in _EXPL:
            _EXPL[key] = shap.Explainer(
                lambda A: m.predict_proba(pd.DataFrame(A, columns=feats))[:, 1], bg.values)
        return list(_EXPL[key](X.values).values[0]), "shap"
    base, med, out = m.predict_proba(X)[0, 1], bg.median(), []
    for c in feats:
        X2 = X.copy()
        X2[c] = med[c]
        out.append(float(base - m.predict_proba(X2)[0, 1]))
    return out, "occlusion"


def band(ratio):
    return ("Lower than average" if ratio < 1 else "Above average" if ratio < 2
            else "High" if ratio < 4 else "Very high")


def narrate(name, res):
    """Plain-language explanation: Claude if ANTHROPIC_API_KEY is set, otherwise a template."""
    drivers = ", ".join(d["label"] for d in res["drivers"] if d["impact"] > 0) or "none of the checked factors"
    plain = (f"Compared with people in the study data, your {name} risk is {res['band'].lower()} "
             f"(about {res['risk_percent']}%). Main factors raising it: {drivers}.")
    if not os.getenv("ANTHROPIC_API_KEY"):
        return plain
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"), max_tokens=300,
            system=("You explain health screening results in simple, kind language for a layperson. "
                    "Use ONLY the facts given. Do not diagnose or name medicines, and remind the reader "
                    "this is a screening aid. Maximum 80 words."),
            messages=[{"role": "user", "content": plain + " Advice available: " + "; ".join(res["advice"])}])
        return msg.content[0].text
    except Exception:
        return plain


def predict(person):
    p = {**DEFAULTS, **person}
    out = {}
    for key, row in rows(p).items():
        if key not in BUNDLES:
            out[key] = {"error": "model not trained yet: run train.py"}
            continue
        b = BUNDLES[key]
        X = pd.DataFrame([row], columns=b["features"])
        prob = float(b["model"].predict_proba(X)[0, 1])
        vals, how = contributions(key, X)
        drivers = sorted(({"feature": f, "label": LABEL.get(f, f), "impact": float(v)}
                          for f, v in zip(b["features"], vals)), key=lambda d: -abs(d["impact"]))[:4]
        advice = [ADVICE[d["feature"]] for d in drivers if d["impact"] > 0 and d["feature"] in ADVICE]
        res = {"risk_percent": round(prob * 100, 1), "band": band(prob / b["base_rate"]),
               "ratio": round(prob / b["base_rate"], 2),
               "model": b["model_name"], "explainer": how, "drivers": drivers, "advice": advice}
        res["explanation"] = narrate(key, res)
        out[key] = res
    return out
