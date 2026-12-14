# Monthly Car Sales Forecasting 
### website link: https://assignment11-fdno.onrender.com/

## Project Overview

This project uses machine learning to forecast monthly car sales based on historical sales data. An XGBoost regression model predicts the following month's sales using the previous six months as input.

The project includes a trained machine learning model, a FastAPI backend, and a simple web interface that allows users to enter sales data and receive a prediction.

## Technologies Used

- Python
- Pandas and NumPy
- XGBoost
- Scikit-learn
- FastAPI
- HTML and CSS
- Render (deployment)

## Dataset

The project uses the `monthly-car-sales.csv` dataset, which contains 108 monthly observations from January 1960 through December 1968.

The dataset includes:
- `Month`: The month and year of the observation.
- `Sales`: The number of monthly car sales.

Six lag features were created to represent the previous six months of sales. After creating these features and removing rows without a complete six-month history, 102 observations remained.

## Model Development

An XGBoost Regressor was trained to predict monthly car sales using the six previous months.

**Model parameters:**
- Estimators: 300
- Maximum depth: 3
- Learning rate: 0.03
- Subsample: 0.8
- Objective: Squared error regression
- Random state: 42

The data was divided chronologically, using the first 80% for training and the remaining 20% for testing.

### Model Evaluation

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 2,164.81 |
| Root Mean Squared Error (RMSE) | 2,905.20 |
| R-squared (R²) | 0.4120 |

After evaluation, the final model was retrained using all 102 observations and saved as `model/model.json` for use by the API.

## Application Features

- Accepts six consecutive months of sales data.
- Uses the trained XGBoost model to forecast the next month.
- Validates that exactly six non-negative sales values are entered.
- Displays the predicted sales value through a web interface.
- Provides a FastAPI prediction endpoint.

## Project Structure

```text
car-sales-forecast/
│
├── app.py
├── requirements.txt
├── README.md
│
├── model/
│   └── model.json
│
└── frontend/
    └── index.html
```

## Running the Application Locally

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd car-sales-forecast
```

2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Start the FastAPI application:

```bash
uvicorn app:app --reload
```

4. Open the application in your browser:

```text
http://127.0.0.1:8000
```

The API documentation is also available at:

```text
http://127.0.0.1:8000/docs
```

## Prediction API

The application provides a POST endpoint:

```text
/predict
```

Example request:

```json
{
  "sales": [18024, 16722, 14385, 21342, 17180, 14577]
}
```

Example response:

```json
{
  "prediction": 12171.71
}
```

The six input values must be entered in chronological order, from oldest month to most recent month.

## Deployment

The application is designed to be deployed using Render.

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`

**Live Application:** Add your Render URL here.

## Project Objective

The goal of this project is to demonstrate how machine learning can be applied to time-series forecasting and made accessible through a simple web application. It combines model development, API creation, and deployment into one end-to-end machine learning project.
