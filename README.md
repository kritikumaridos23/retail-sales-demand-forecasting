# Retail Sales Demand Forecasting

Predict future retail sales using Machine Learning (Random Forest).

## 📊 Project Overview
This project forecasts daily sales for multiple stores and products using historical sales data, promotions, and time-based features.

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (Random Forest Regressor)
- Matplotlib

## 📁 Project Structure
retail-sales-demand-forecasting/
data / sales_data.csv
src / generate_data.py, preprocess.py, train_model.py, forecast.py, visualize.py
models / model.pkl
README.mdHow to Run:
python src/generate_data.py
python src/preprocess.py
python src/train_model.py
python src/forecast.py
python src/visualize.pyFeatures Used:Lag features (lag_7, lag_14)Rolling Mean (7 days)Day of Week, Month, Weekend flagPromotion, PriceResults:
Model: Random Forest Regressor
MAE: 11.20
RMSE: 13.80 Author: Krity 
