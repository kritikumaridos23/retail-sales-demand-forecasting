import pandas as pd
import pickle
from preprocess import load_and_preprocess

with open('models/model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/features.pkl', 'rb') as f:
    features = pickle.load(f)

df = load_and_preprocess()
df = pd.get_dummies(df, columns=['store', 'product'], drop_first=True)

for col in features:
    if col not in df.columns:
        df[col] = 0

X = df[features].tail(30)
pred = model.predict(X)

print("Last 30 days - Actual vs Predicted:")
print("Actual:", list(df['sales'].tail(10).values))
print("Predicted:", [round(p, 1) for p in pred[-10:]])
print("\nForecast done!")