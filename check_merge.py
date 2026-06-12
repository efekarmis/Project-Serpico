"""
Merge Dogrulama: test_predictions.csv x yeniden hesaplanan fraud_rate
S2 fraud'larinda terminal_fraud_rate_7d > 0 olan oran.
Beklenti: ~70-80%.  %3 cikarsa merge veya fraud_rate hesabinda hata var.
"""
import os, sys, gc, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

PROJECT_ROOT  = r'C:\Users\atabe\Projects\Project_Serpico'
RAW_DIR       = os.path.join(PROJECT_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from sentinel.feature_engineering import engineer_edge_features

# ── 1. Ham veri yukle ──────────────────────────────────────────
t0 = time.time()
files = sorted([f for f in os.listdir(RAW_DIR)
                if f.endswith('.pkl') and f != 'gang_profiles.pkl'])
dfs = [pd.read_pickle(os.path.join(RAW_DIR, f)) for f in files]
df_raw = pd.concat(dfs, ignore_index=True)
del dfs; gc.collect()
print(f"Ham veri: {len(df_raw):,} satir, {time.time()-t0:.1f}s")

# ── 2. Feature engineering (terminal_fraud_rate hesabi icin) ───
t1 = time.time()
df = engineer_edge_features(df_raw.copy())
print(f"Feature engineering: {time.time()-t1:.1f}s")

# ── 3. Temporal split (train_golden_test.py ile ayni) ──────────
num_days  = df['TX_TIME_DAYS'].max() + 1
val_end   = int(num_days * 0.85)   # 155
test_mask = (df['TX_TIME_DAYS'] > val_end).values
print(f"Test satiri: {test_mask.sum():,}  (gunler {val_end+1}-{int(df['TX_TIME_DAYS'].max())})")

# ── 4. test_predictions.csv yukle ─────────────────────────────
pred_path = os.path.join(PROCESSED_DIR, 'test_predictions.csv')
test_pred = pd.read_csv(pred_path)
print(f"test_predictions.csv: {len(test_pred):,} satir")

# ── 5. Yeniden hesaplanan fraud_rate'leri TRANSACTION_ID uzerinden birlestir
test_fr = df.loc[test_mask, ['TRANSACTION_ID',
                              'terminal_fraud_rate_7d',
                              'terminal_fraud_rate_28d']]

merged = test_pred.merge(test_fr, on='TRANSACTION_ID', how='inner')
print(f"\nMerge sonrasi: {len(merged):,} satir  (inner join)")
print(f"  Eslesen: {len(merged):,} / {len(test_pred):,} test_pred satirindan")
print(f"  Eksik  : {len(test_pred) - len(merged):,}")

nan7  = merged['terminal_fraud_rate_7d'].isna().sum()
nan28 = merged['terminal_fraud_rate_28d'].isna().sum()
print(f"  NaN terminal_fraud_rate_7d : {nan7}")
print(f"  NaN terminal_fraud_rate_28d: {nan28}")

# ── 6. S2 fraud'larinda terminal_fraud_rate_7d > 0 orani ───────
s2_fraud = merged[(merged['TX_FRAUD_SCENARIO'] == 2) & (merged['TX_FRAUD'] == 1)]
n_s2       = len(s2_fraud)
n_visible  = (s2_fraud['terminal_fraud_rate_7d'] > 0).sum()
n_blind    = (s2_fraud['terminal_fraud_rate_7d'] == 0).sum()
pct_vis    = n_visible / max(1, n_s2) * 100

print(f"\n{'='*55}")
print(f"  S2 fraud toplam          : {n_s2:,}")
print(f"  fraud_rate_7d > 0 (gorur): {n_visible:,}  ({pct_vis:.1f}%)")
print(f"  fraud_rate_7d = 0 (kor)  : {n_blind:,}  ({100-pct_vis:.1f}%)")
print(f"{'='*55}")

if pct_vis >= 60:
    print(f"  OK — merge ve fraud_rate hesabi tutarli (beklenti ~70-80%)")
elif pct_vis < 10:
    print(f"  HATA — %3-10 arasi cikti; merge veya fraud_rate hesabinda bug var!")
    print(f"  Kontrol: TRANSACTION_ID degerleri otusuyor mu?")
    ids_pred = set(test_pred['TRANSACTION_ID'])
    ids_fr   = set(test_fr['TRANSACTION_ID'])
    print(f"  test_pred TRANSACTION_ID ornegi: {sorted(list(ids_pred))[:5]}")
    print(f"  test_fr   TRANSACTION_ID ornegi: {sorted(list(ids_fr))[:5]}")
    print(f"  Kesisim: {len(ids_pred & ids_fr):,} / {len(ids_pred):,}")
else:
    print(f"  DIKKAT — beklenti disinda, manuel inceleme gerekli")

# ── 7. Ek: 28d penceresi kontrolu ─────────────────────────────
n_vis28 = (s2_fraud['terminal_fraud_rate_28d'] > 0).sum()
print(f"\n  Ek: fraud_rate_28d > 0 : {n_vis28:,}  ({n_vis28/max(1,n_s2)*100:.1f}%)")
print(f"  (28d pencere daha genis oldugu icin 7d'den buyuk ya da esit olmali)")

# ── 8. Normal islemler kontrolu ───────────────────────────────
normals = merged[merged['TX_FRAUD'] == 0]
pct_norm_vis = (normals['terminal_fraud_rate_7d'] > 0).mean() * 100
print(f"\n  Normal islemlerde fraud_rate_7d > 0: {pct_norm_vis:.1f}%")
print(f"  (Normal: dusuk olmali; S2: yuksek olmali)")

print(f"\nToplam sure: {time.time()-t0:.1f}s")
