import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.feature_selection import RFE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

filename = 'spgi_monthly_with_volume.csv'
print(f"--- ΒΗΜΑ Γ: Μείωση Διαστάσεων (Time Series Plot) ---")

try:
    df = pd.read_csv(filename, index_col=0, parse_dates=True)
    print(f"-> Φορτώθηκαν δεδομένα από '{filename}'")
except FileNotFoundError:
    print(f"Σφάλμα: Δεν βρέθηκε το αρχείο. Τρέξε πρώτα το Βήμα Α.")
    exit()

sigma_val = 1.0
print(f"-> Εφαρμογή Gaussian Filter (sigma={sigma_val})...")

col_price = 'Close' if 'Close' in df.columns else 'Close_Smoothed'
col_vol = 'Volume' if 'Volume' in df.columns else 'Volume_Smoothed'

df['Close_Smoothed'] = gaussian_filter1d(df[col_price], sigma=sigma_val)
df['Volume_Smoothed'] = gaussian_filter1d(df[col_vol], sigma=sigma_val)

df['close_t-1'] = df['Close_Smoothed'].shift(1)
df['close_t-2'] = df['Close_Smoothed'].shift(2)
df['volume_t-1'] = df['Volume_Smoothed'].shift(1)
df['volume_t-2'] = df['Volume_Smoothed'].shift(2)

df = df.dropna()

split_date = '2024-01-01'
features = ['close_t-1', 'close_t-2', 'volume_t-1', 'volume_t-2']
target = 'Close_Smoothed'

X = df[features]
y = df[target]

X_train = X[X.index < split_date]
y_train = y[y.index < split_date]
X_val = X[X.index >= split_date]
y_val = y[y.index >= split_date]

print(f"Train samples: {len(X_train)}, Validation samples: {len(X_val)}")



pca_pipeline = make_pipeline(StandardScaler(), PCA(n_components=2), LinearRegression())
pca_pipeline.fit(X_train, y_train)
pred_pca = pca_pipeline.predict(X_val)


fa_pipeline = make_pipeline(StandardScaler(), FactorAnalysis(n_components=2, rotation='varimax'), LinearRegression())
fa_pipeline.fit(X_train, y_train)
pred_fa = fa_pipeline.predict(X_val)


selector = RFE(estimator=LinearRegression(), n_features_to_select=2)
selector.fit(X_train, y_train)
selected_feats = [f for f, s in zip(features, selector.support_) if s]
print(f"-> Wrapper RFE επέλεξε: {selected_feats}")


X_train_rfe = X_train[selected_feats]
X_val_rfe = X_val[selected_feats]
model_rfe = LinearRegression()
model_rfe.fit(X_train_rfe, y_train)
pred_rfe = model_rfe.predict(X_val_rfe)


def print_metrics(name, true, pred):
    mae = mean_absolute_error(true, pred)
    rmse = np.sqrt(mean_squared_error(true, pred))
    print(f"{name:20} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}")

print("\n--- ΣΥΓΚΡΙΣΗ ΣΦΑΛΜΑΤΩΝ ---")
print_metrics("PCA (2 Comp)", y_val, pred_pca)
print_metrics("Factor Analysis", y_val, pred_fa)
print_metrics("Wrapper (RFE)", y_val, pred_rfe)


plt.figure(figsize=(14, 7))


plt.plot(y_val.index, y_val, label='Πραγματικά (Real)', color='black', linewidth=2.5)


plt.plot(y_val.index, pred_pca, label='PCA Prediction', linestyle='--', color='blue', alpha=0.8)
plt.plot(y_val.index, pred_fa, label='Factor Analysis', linestyle='-.', color='green', alpha=0.8)
plt.plot(y_val.index, pred_rfe, label='Wrapper (RFE)', linestyle=':', color='red', linewidth=2)

plt.title('Σύγκριση Προβλέψεων Μείωσης Διάστασης (PCA vs FA vs Wrapper)')
plt.ylabel('Τιμή (Smoothed)')
plt.legend()
plt.grid(True)
plt.show()