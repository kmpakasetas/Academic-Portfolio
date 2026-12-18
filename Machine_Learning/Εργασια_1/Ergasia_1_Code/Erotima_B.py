import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d  
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline

filename = 'spgi_monthly_with_volume.csv'
print(f"--- ΒΗΜΑ Β: Πολυωνυμική Παλινδρόμηση με L1/L2 Regularization ---")

try:
    df = pd.read_csv(filename, index_col=0, parse_dates=True)
    print(f"-> Φορτώθηκαν δεδομένα από '{filename}'")
except FileNotFoundError:
    print(f"Σφάλμα: Δεν βρέθηκε το αρχείο '{filename}'. Τρέξε πρώτα το Βήμα Α.")
    exit()


sigma_val = 1.0  
print(f"-> Εφαρμογή Gaussian Filter με sigma={sigma_val}...")

if 'Close' in df.columns:
    df['Close_Smoothed'] = gaussian_filter1d(df['Close'], sigma=sigma_val)
else:
    print("Προσοχή: Δεν βρέθηκε η στήλη 'Close', χρησιμοποιείται η υπάρχουσα 'Close_Smoothed'.")


df['close_t-1'] = df['Close_Smoothed'].shift(1)
df['close_t-2'] = df['Close_Smoothed'].shift(2)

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

print(f"Δεδομένα Εκπαίδευσης: {len(X_train)} μήνες")
print(f"Δεδομένα Επικύρωσης: {len(X_val)} μήνες")

poly_degree = 2 



ridge_alpha = 10.0 
ridge_model = make_pipeline(
    PolynomialFeatures(degree=poly_degree, include_bias=False),
    StandardScaler(),
    Ridge(alpha=ridge_alpha) 
)

lasso_alpha = 0.5
lasso_model = make_pipeline(
    PolynomialFeatures(degree=poly_degree, include_bias=False),
    StandardScaler(),
    Lasso(alpha=lasso_alpha, max_iter=20000) 
)

print("\nΕκπαίδευση μοντέλων...")
ridge_model.fit(X_train, y_train)
lasso_model.fit(X_train, y_train)

train_pred_ridge = ridge_model.predict(X_train)
train_pred_lasso = lasso_model.predict(X_train)

val_pred_ridge = ridge_model.predict(X_val)
val_pred_lasso = lasso_model.predict(X_val)

def print_metrics(true, pred, name):
    mae = mean_absolute_error(true, pred)
    rmse = np.sqrt(mean_squared_error(true, pred))
    print(f"{name:30} -> MAE: {mae:.4f}, RMSE: {rmse:.4f}")

print("\n--- ΑΠΟΤΕΛΕΣΜΑΤΑ ΣΦΑΛΜΑΤΩΝ ---")
print(">> Σύνολο ΕΚΠΑΙΔΕΥΣΗΣ (Train):")
print_metrics(y_train, train_pred_ridge, "Ridge (L2) Train")
print_metrics(y_train, train_pred_lasso, "Lasso (L1) Train")

print("\n>> Σύνολο ΕΠΙΚΥΡΩΣΗΣ (Validation):")
print_metrics(y_val, val_pred_ridge, "Ridge (L2) Validation")
print_metrics(y_val, val_pred_lasso, "Lasso (L1) Validation")

feature_names = ridge_model.named_steps['polynomialfeatures'].get_feature_names_out(features)

print(f"\n--- ΠΑΡΑΜΕΤΡΟΙ LASSO (Alpha={lasso_alpha}) ---")
print("Το Lasso κρατάει μόνο τα σημαντικά χαρακτηριστικά και μηδενίζει τα υπόλοιπα:")
lasso_coefs = lasso_model.named_steps['lasso'].coef_
intercept = lasso_model.named_steps['lasso'].intercept_

print(f"Intercept (b0): {intercept:.4f}")
for name, coef in zip(feature_names, lasso_coefs):
    if abs(coef) > 0.001: 
        print(f"  {name}: {coef:.4f}")

plt.figure(figsize=(12, 6))
plt.plot(y_train.index[-24:], y_train[-24:], label='Train Data (Last 2 Years)', color='gray', alpha=0.5)

plt.plot(y_val.index, y_val, label='Πραγματικά (Real)', color='black', linewidth=2)

plt.plot(y_val.index, val_pred_ridge, label=f'Ridge (L2) alpha={ridge_alpha}', linestyle='--', color='blue')
plt.plot(y_val.index, val_pred_lasso, label=f'Lasso (L1) alpha={lasso_alpha}', linestyle='-.', color='red')

plt.title(f'Πολυωνυμική Παλινδρόμηση (Degree={poly_degree}, με L1/L2 Regulation)')
plt.legend()
plt.grid(True)
plt.show()