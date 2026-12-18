import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LinearRegression
from pandas.tseries.offsets import MonthEnd
import warnings


warnings.filterwarnings('ignore')


filename = 'spgi_monthly_with_volume.csv'
print(f"--- ΒΗΜΑ Δ (FINAL): Πρόβλεψη Δεκ '25 & Ιαν '26 (Χωρίς Real) ---")

try:
    df = pd.read_csv(filename, index_col=0, parse_dates=True)
    df = df.sort_index()
except FileNotFoundError:
    print("Σφάλμα: Δεν βρέθηκε το αρχείο.")
    exit()

# Gaussian Filter
sigma_val = 1.0
col_price = 'Close' if 'Close' in df.columns else 'Close_Smoothed'
col_vol = 'Volume' if 'Volume' in df.columns else 'Volume_Smoothed'

df['Close_Smoothed'] = gaussian_filter1d(df[col_price], sigma=sigma_val)
df['Volume_Smoothed'] = gaussian_filter1d(df[col_vol], sigma=sigma_val)


df['close_t-1'] = df['Close_Smoothed'].shift(1)
df['close_t-2'] = df['Close_Smoothed'].shift(2)
df['volume_t-1'] = df['Volume_Smoothed'].shift(1)
df['volume_t-2'] = df['Volume_Smoothed'].shift(2)
df = df.dropna()



cutoff_date = '2025-11-30'
train_df = df[df.index <= cutoff_date].copy()


features = ['close_t-1', 'close_t-2', 'volume_t-1', 'volume_t-2']
target = 'Close_Smoothed'
model = LinearRegression()
model.fit(train_df[features], train_df[target])


last_known_row = train_df.iloc[-1] 


input_dec = pd.DataFrame([[
    last_known_row['Close_Smoothed'],  
    last_known_row['close_t-1'],       
    last_known_row['Volume_Smoothed'], 
    last_known_row['volume_t-1']      
]], columns=features)

pred_dec = model.predict(input_dec)[0]


input_jan = pd.DataFrame([[
    pred_dec,                         
    last_known_row['Close_Smoothed'],  
    last_known_row['Volume_Smoothed'],
    last_known_row['Volume_Smoothed']  
]], columns=features)

pred_jan = model.predict(input_jan)[0]


plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(12, 7))


history_plot = train_df.iloc[-18:]
ax.plot(history_plot.index, history_plot['Close_Smoothed'], 
        label='Ιστορικά (Training Data)', color='#003366', linewidth=2.5, marker='o')


pred_dates = [train_df.index[-1], train_df.index[-1] + MonthEnd(1), train_df.index[-1] + MonthEnd(2)]
pred_values = [last_known_row['Close_Smoothed'], pred_dec, pred_jan]

ax.plot(pred_dates, pred_values, label='Πρόβλεψη (Forecast)', 
        color='#FF4500', linestyle='--', linewidth=2.5, marker='X', markersize=10)


def add_label(x, y, text, color, offset=(0, 15)):
    ax.annotate(text, (x, y), xytext=offset, textcoords='offset points',
                ha='center', fontsize=10, fontweight='bold', color='white',
                bbox=dict(boxstyle="round,pad=0.3", fc=color, ec=color, alpha=0.8))

add_label(pred_dates[1], pred_dec, f"{pred_dec:.1f}", '#FF4500')
add_label(pred_dates[2], pred_jan, f"{pred_jan:.1f}", '#FF4500')


ax.axvline(x=train_df.index[-1], color='gray', linestyle=':', linewidth=2)
ax.text(pred_dates[1], ax.get_ylim()[1] - 5, "FUTURE", color='#FF4500', fontsize=12, fontweight='bold', ha='center')

ax.set_title('Πρόβλεψη Τιμής: Δεκέμβριος 2025 & Ιανουάριος 2026', fontsize=16, weight='bold')
ax.legend(loc='upper left', frameon=True, shadow=True, fontsize=11)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
fig.autofmt_xdate()

plt.tight_layout()
plt.show()