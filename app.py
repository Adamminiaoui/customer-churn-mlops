"""Atelier 4 - API REST de prédiction Customer Churn (FastAPI)."""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict as predict_model

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "churn_model.pkl"
FEATURES = [
    "CreditScore", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


class CustomerFeatures(BaseModel):
    """Variables identiques aux neuf colonnes de prepare_data()."""

    CreditScore: int = Field(ge=0)
    Gender: Literal[0, 1] = Field(description="Female=0, Male=1")
    Age: int = Field(ge=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=0)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 650,
                "Gender": 1,
                "Age": 35,
                "Tenure": 5,
                "Balance": 80000.0,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 60000.0,
            }
        }
    }


@lru_cache(maxsize=1)
def get_model():
    """Charger une seule fois le modèle local de confiance."""
    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Modèle introuvable. Lancez : python main.py --action train",
        )
    # joblib n'est sûr que pour les modèles locaux de confiance.
    return load_model(str(MODEL_PATH))


@app.get("/health")
def health():
    """Vérifier que le serveur et le fichier modèle sont disponibles."""
    return {"status": "ok", "model_available": MODEL_PATH.is_file()}


@app.post("/predict")
def predict(customer: CustomerFeatures):
    """Prédire 1 si le client part, sinon 0."""
    model = get_model()
    values = customer.model_dump()
    features = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    try:
        prediction = int(predict_model(model, features)[0])
        result = {"prediction": prediction, "will_churn": bool(prediction)}
        return result
    except Exception as exc:
        log.exception("Échec de la prédiction")
        raise HTTPException(status_code=500, detail="Prediction failed; check API logs") from exc
