"""Builds lifecheck_live.html: a single-file version that runs in the browser (no backend).
It embeds logistic-regression models trained on your data. Run: python build_live.py"""
import json, re
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train import load_diabetes, load_heart

M = {}
for key, loader in (("diabetes", load_diabetes), ("heart", load_heart)):
    X, y = loader()
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    M[key] = {"f": list(X.columns), "mu": [round(v, 5) for v in p[1].mean_], "sd": [round(v, 5) for v in p[1].scale_],
              "w": [round(v, 5) for v in p[2].coef_[0]], "b": round(float(p[2].intercept_[0]), 5),
              "base": round(float(ytr.mean()), 4)}

JS = '''const M=__M__;
const LABEL={HighBP:"High blood pressure",HighChol:"High cholesterol",BMI:"Body weight (BMI)",Smoker:"Smoking",PhysActivity:"Physical activity",Fruits:"Fruit intake",Veggies:"Vegetable intake",HvyAlcoholConsump:"Heavy alcohol use",Sex:"Sex",Age:"Age",male:"Sex",age:"Age",currentSmoker:"Smoking",BPMeds:"Blood pressure medication",diabetes:"Diabetes",totChol:"Cholesterol level",sysBP:"Blood pressure"};
const SMOKE="Quitting smoking is the biggest single change; ask your doctor about help to quit.",SALT="Reduce salt, stay active, and check your blood pressure regularly.",CHOL="Cut fried and processed food and get your cholesterol checked.";
const ADVICE={BMI:"Losing even 5% of body weight lowers risk; start by cutting sugary drinks and snacks.",PhysActivity:"Aim for 30 minutes of brisk walking most days; start with 10 minutes after meals.",Smoker:SMOKE,currentSmoker:SMOKE,HighBP:SALT,sysBP:SALT,Fruits:"Add a portion of fruit to your daily routine.",Veggies:"Add vegetables to at least two meals a day.",HvyAlcoholConsump:"Cut back on alcohol; fewer drinks per week helps blood sugar and blood pressure.",HighChol:CHOL,totChol:CHOL};
function rowsOf(p){const bmi=p.weight_kg/Math.pow(p.height_cm/100,2),ac=Math.min(13,Math.max(1,Math.floor((p.age-20)/5)+1)),ch=p.total_chol||200,n=Number;
return{diabetes:[n(p.high_bp||p.systolic_bp>=140),n(p.high_chol||ch>=240),bmi,n(p.smoker),n(p.active),n(p.fruits),n(p.veggies),n(p.heavy_alcohol),n(p.male),ac],
heart:[n(p.male),p.age,n(p.smoker),n(p.bp_meds),n(p.has_diabetes),ch,p.systolic_bp,bmi]};}
function runModel(key,row){const m=M[key];let z=m.b;const imp=m.f.map((f,i)=>{const c=m.w[i]*(row[i]-m.mu[i])/m.sd[i];z+=c;return{feature:f,label:LABEL[f]||f,impact:c};});
const prob=1/(1+Math.exp(-z)),r=prob/m.base,band=r<1?"Lower than average":r<2?"Above average":r<4?"High":"Very high";
const drivers=imp.sort((a,b)=>Math.abs(b.impact)-Math.abs(a.impact)).slice(0,4);
const advice=drivers.filter(d=>d.impact>0&&ADVICE[d.feature]).map(d=>ADVICE[d.feature]);
const pct=Math.round(prob*1000)/10,names=drivers.filter(d=>d.impact>0).map(d=>d.label).join(", ")||"none of the checked factors";
return{risk_percent:pct,ratio:Math.round(r*100)/100,band,model:"logistic regression",drivers,advice,explanation:"Compared with people in the study data, your "+key+" risk is "+band.toLowerCase()+" (about "+pct+"%). Main factors raising it: "+names+"."};}
async function predict(b){const r=rowsOf(b);return{diabetes:runModel("diabetes",r.diabetes),heart:runModel("heart",r.heart)};}'''.replace("__M__", json.dumps(M))

html = open("static/index.html").read()
html = re.sub(r"async function predict\(b\)\{.*?return r\.json\(\);\}", lambda m: JS, html, flags=re.S)
html = html.replace("Nothing you enter is stored.", "Nothing you enter is stored or sent anywhere: the calculation runs in your browser.")
open("lifecheck_live.html", "w").write(html)
print("Wrote lifecheck_live.html")
