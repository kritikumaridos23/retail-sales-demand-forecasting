import pandas as pd
import pickle
import matplotlib.pyplot as plt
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

X = df[features]
df['predicted'] = model.predict(X)

# Last 100 days ka graph
last = df.tail(100)

plt.figure(figsize=(12, 6))
plt.plot(last['date'], last['sales'], label='Actual Sales', color='#2563EB', linewidth=2)
plt.plot(last['date'], last['predicted'], label='Predicted Sales', color='#F97316', linewidth=2, linestyle='--')
plt.title('Retail Sales - Actual vs Predicted (Last 100 Days)', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('sales_forecast_graph.png', dpi=300)
print("Graph saved! sales_forecast_graph.png")
plt.show()