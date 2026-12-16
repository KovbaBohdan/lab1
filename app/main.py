from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path("models/latest_model.joblib")

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Customer Churn Prediction API", lifespan=lifespan)


class ChurnRequest(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 70.0
    TotalCharges: float = 850.0


def prepare_input(payload: ChurnRequest) -> pd.DataFrame:
    """Перетворює JSON-запит у таблицю з тими самими колонками, що й під час навчання."""
    input_df = pd.DataFrame([payload.model_dump()])
    input_df = pd.get_dummies(input_df)

    expected_columns = getattr(model, "feature_names_in_", None)
    if expected_columns is None:
        raise HTTPException(status_code=500, detail="Model does not store training feature names")

    return input_df.reindex(columns=expected_columns, fill_value=0).astype(float)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(payload: ChurnRequest) -> Dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    input_df = prepare_input(payload)

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    return {
        "churn_prediction": prediction,
        "churn_probability": round(probability, 4),
        "risk_label": "high" if probability >= 0.5 else "low",
    }
