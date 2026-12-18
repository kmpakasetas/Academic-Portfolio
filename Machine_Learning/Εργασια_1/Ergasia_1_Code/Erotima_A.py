import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


SYMBOL = 'SPGI'



print(f"--- Λήψη Μηνιαίων Δεδομένων (Price + Volume) για {SYMBOL} ---")

try:
    r = requests.get(url)
    data = r.json()

    
    if "Monthly Time Series" not in data:
        print("Σφάλμα API:", data)
        exit()

  
    df = pd.DataFrame.from_dict(data["Monthly Time Series"], orient='index')
    
    
    df = df.rename(columns={"4. close": "Close", "5. volume": "Volume"})
    df = df[["Close", "Volume"]] 
    df = df.astype(float)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    print(f"-> Λήφθηκαν {len(df)} μηνιαίες εγγραφές.")

    # --- GAUSSIAN FILTER ---
    
    df['Close_Smoothed'] = gaussian_filter1d(df['Close'], sigma=1)
    df['Volume_Smoothed'] = gaussian_filter1d(df['Volume'], sigma=1)

    
    
    df['close_t-1'] = df['Close_Smoothed'].shift(1)
    df['close_t-2'] = df['Close_Smoothed'].shift(2)
    
    
    df['volume_t-1'] = df['Volume_Smoothed'].shift(1)
    df['volume_t-2'] = df['Volume_Smoothed'].shift(2)
    
   
    df = df.dropna()
    
    df.to_csv('spgi_monthly_with_volume.csv')
    print("Τα δεδομένα αποθηκεύτηκαν στο 'spgi_monthly_with_volume.csv'")

    split_date = '2024-01-01'

    
    features = ['close_t-1', 'close_t-2', 'volume_t-1', 'volume_t-2']
    target = 'Close_Smoothed'

    X = df[features]
    y = df[target]

    X_train = X[X.index < split_date]
    y_train = y[y.index < split_date]
    
    X_val = X[X.index >= split_date]
    y_val = y[y.index >= split_date]
    
    
    val_df_full = df[df.index >= split_date]

    print(f"\n--- ΣΤΑΤΙΣΤΙΚΑ ---")
    print(f"Μήνες Εκπαίδευσης (<2024): {len(X_train)}")
    print(f"Μήνες Πρόβλεψης (2024-2025): {len(X_val)}")

    if len(X_train) == 0:
        print("Σφάλμα: Δεν υπάρχουν δεδομένα εκπαίδευσης.")
        exit()

    model = LinearRegression()
    model.fit(X_train, y_train)

    print(f"\n--- ΜΟΝΤΕΛΟ (Συντελεστές) ---")
    print(f"Intercept (b0): {model.intercept_:.4f}")
    for feat, coef in zip(features, model.coef_):
        print(f"  {feat}: {coef:.8f}") 

    
    
    pred_a = model.predict(X_val)

    current_input = X_val.iloc[0].values.copy()
    pred_b = []

    for i in range(len(X_val)):
        pred = model.predict(current_input.reshape(1, -1))[0]
        pred_b.append(pred)
        
        if i < len(X_val) - 1:
            
            current_input[1] = current_input[0] 
            current_input[0] = pred             
           
            real_vol_current = val_df_full.iloc[i]['Volume_Smoothed']
            
            
            current_input[3] = current_input[2]
            current_input[2] = real_vol_current

    def metrics(true, pred, name):
        mae = mean_absolute_error(true, pred)
        rmse = np.sqrt(mean_squared_error(true, pred))
        print(f"{name} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}")

    print("\n--- ΑΠΟΤΕΛΕΣΜΑΤΑ (Με Volume) ---")
    metrics(y_val, pred_a, "Μέθοδος Α (One-step)")
    metrics(y_val, pred_b, "Μέθοδος Β (Recursive)")

    plt.figure(figsize=(12, 6))
    plt.plot(y_train.index[-24:], y_train[-24:], label='Εκπαίδευση (2022-2023)', color='gray')
    plt.plot(y_val.index, y_val, label='Πραγματικά (2024-2025)', color='black', linewidth=2)
    plt.plot(y_val.index, pred_a, label='Πρόβλεψη Α (One-step)', linestyle='--', color='blue')
    plt.plot(y_val.index, pred_b, label='Πρόβλεψη Β (Recursive)', linestyle='-.', color='red')
    
    plt.title(f'Πρόβλεψη SPGI: 2024-2025 (Monthly API Data with Volume)')
    plt.legend()
    plt.grid(True)
    plt.show()

except Exception as e:
    print("Σφάλμα:", e)