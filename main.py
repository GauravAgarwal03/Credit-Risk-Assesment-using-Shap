from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(BASE_DIR / "credit_risk_model.pkl")
    app.state.threshold = float(joblib.load(BASE_DIR / "best_threshold.pkl"))
    yield

app = FastAPI(lifespan=lifespan)


#The only columns that user will see and provide inputs.
class LoanApplication(BaseModel): #Pydantic Model (Validation)
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int



@app.post('/predict')
def predict(data: LoanApplication):
    input_df = pd.DataFrame([data.model_dump()])
    probability = app.state.model.predict_proba(input_df)[:, 1][0]
    prediction = int(probability >= app.state.threshold)

    return {
        "default_probability": float(probability),
        "default_prediction": prediction,
        "threshold": app.state.threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }

app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")