import pandas as pd

def load_and_preprocess(path='data/sales_data.csv'):
    df = pd.read_csv(path, parse_dates=['date'])
    df = df.sort_values(['store', 'product', 'date'])
    
    # Time features
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    
    # Lag features - pichle 7 aur 14 din ki sales
    df['lag_7'] = df.groupby(['store', 'product'])['sales'].shift(7)
    df['lag_14'] = df.groupby(['store', 'product'])['sales'].shift(14)
    
    # Rolling mean - pichle 7 din ka average
    df['rolling_mean_7'] = df.groupby(['store', 'product'])['sales'].transform(
        lambda x: x.shift(1).rolling(7).mean()
    )
    
    df = df.dropna()
    return df

if __name__ == '__main__':
    df = load_and_preprocess()
    print(df.head())
    print(f"Preprocessed shape: {df.shape}")