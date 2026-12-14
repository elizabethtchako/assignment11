
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import os

from xgboost import XGBRegressor
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Get the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the pre-trained XGBoost model
model_path = os.path.join(BASE_DIR, "model", "model.json")

model = XGBRegressor()
model.load_model(model_path)

# Initialize FastAPI application
app = FastAPI(
    title="Car Sales Forecast API",
    description="Predicts next month's car sales using six previous months.",
    version="1.0"
)

# Allow frontend access (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request body schema
class SalesInput(BaseModel):
    sales: list[float]

# Mount the frontend directory
frontend_path = os.path.join(BASE_DIR, "frontend")

app.mount(
    "/static",
    StaticFiles(directory=frontend_path),
    name="static"
)

# Serve index.html at the root
@app.get("/")
def serve_index():
    return FileResponse(
        os.path.join(frontend_path, "index.html")
    )

# Define the prediction endpoint
@app.post("/predict")
async def predict(input: SalesInput):

    # Validate that exactly six values are provided
    if len(input.sales) != 6:
        raise HTTPException(
            status_code=400,
            detail="Exactly 6 months of sales data required."
        )

    # Validate sales values
    if any(value < 0 or not pd.notna(value) for value in input.sales):
        raise HTTPException(
            status_code=400,
            detail="Sales values must be non-negative numbers."
        )

    # Organize the six input values into model features
    features = [
        "sales_lag_6",
        "sales_lag_5",
        "sales_lag_4",
        "sales_lag_3",
        "sales_lag_2",
        "sales_lag_1"
    ]

    data = pd.DataFrame(
        [input.sales],
        columns=features
    )

    # Generate prediction
    prediction = model.predict(data)[0]

    return {
        "prediction": round(float(prediction), 2)
    }
