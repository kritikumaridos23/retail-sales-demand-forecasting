import pandas as pd
import numpy as np
import os

np.random.seed(42)

dates = pd.date_range(start='2024-01-01', end='2025-12-31', freq='D')
stores = ['Store_A', 'Store_B', 'Store_C']
products = ['Product_1', 'Product_2', 'Product_3', 'Product_4']

rows = []
for date in dates:
    for store in stores:
        for product in products:
            base = 50 + np.random.randint(0, 30)
            weekend_boost = 25 if date.dayofweek >= 5 else 0
            seasonal = 20 * np.sin(2 * np.pi * date.dayofyear / 365)
            sales = max(0, int(base + weekend_boost + seasonal + np.random.normal(0, 10)))
            price = np.random.uniform(10, 50)
            
            rows.append({
                'date': date,
                'store': store,
                'product': product,
                'sales': sales,
                'price': round(price, 2),
                'promotion': np.random.choice([0, 1], p=[0.8, 0.2])
            })

df = pd.DataFrame(rows)
os.makedirs('data', exist_ok=True)
df.to_csv('data/sales_data.csv', index=False)
print(f"Data created! Shape: {df.shape}")
print(df.head())