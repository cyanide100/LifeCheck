"""FastAPI backend. Run: uvicorn app:app --reload   (or use simple_server.py if you cannot install FastAPI)"""
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

import core

app = FastAPI(title="LifeCheck")


class Person(BaseModel):
    age: int
    male: bool
    height_cm: float
    weight_kg: float
    systolic_bp: float = 120
    total_chol: float | None = None
    smoker: bool = False
    active: bool = True
    fruits: bool = True
    veggies: bool = True
    heavy_alcohol: bool = False
    high_bp: bool = False
    high_chol: bool = False
    bp_meds: bool = False
    has_diabetes: bool = False


@app.post("/predict")
def predict(p: Person):
    return core.predict(p.model_dump())


@app.get("/")
def home():
    return FileResponse("static/index.html")
