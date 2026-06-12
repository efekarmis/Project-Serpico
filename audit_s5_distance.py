"""
Final Denetim — Salt-okunur olcum scripti (FAZ 2b + tutarlilik kontrolleri)
===========================================================================
1. test_predictions.csv'den senaryo bazli AUROC/AUPRC'yi YENIDEN hesaplar
   (altin_test_final.md tablosuyla karsilastirma icin).
2. Musteri<->terminal mesafe dagilimlari (S5 fraud / S5 isinma / S4 / normal).
   Profiller seed'li oldugundan koordinatlar birebir yeniden uretilir
   (generate_customer_profiles_table seed=0, terminal seed=1 — simulator/generate_data.py
   ile ayni matematik; o dosya import'ta tum simulasyonu calistirdigi icin import edilmez).
3. Mule reuse kontrolu (#4): ayni musteri >1 S5 gang'inde mi?
4. Etiket ezilme izleri: S2 satirlarinda TX_AMOUNT>220 (S1->S2),
   S3 satirlarinda TX_AMOUNT/5>220 (S1->S3).
5. Test donemi (gun>155) senaryo fraud sayilari (dokuman tablosu dogrulamasi).
HICBIR sey yazmaz/degistirmez — yalnizca okur ve stdout'a rapor basar.
"""
import os, glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW  = os.path.join(ROOT, 'data', 'raw')
PROC = os.path.join(ROOT, 'data', 'processed')

# ── 1. test_predictions.csv → metrik yeniden hesabi ──────────────
print("=" * 70)
print("  1. ALTIN TEST METRIK YENIDEN HESABI (test_predictions.csv)")
print("=" * 70)
tp = pd.read_csv(os.path.join(PROC, 'test_predictions.csv'))
print(f"  Satir: {len(tp):,}")
y = tp['TX_FRAUD'].values
sc = tp['TX_FRAUD_SCENARIO'].values
for sid in [1, 2, 3, 4, 5]:
    m = (y == 0) | ((sc == sid) & (y == 1))
    ys, n_pos = y[m], int(y[m].sum())
    row = [f"S{sid}", f"N={n_pos}"]
    for col, tag in [('fraud_prob_xgb', 'XGB'), ('fraud_prob_gnn', 'GNN')]:
        ps = tp.loc[m, col].values
        row.append(f"{tag} AUROC={roc_auc_score(ys, ps):.4f} AUPRC={average_precision_score(ys, ps):.4f}")
    print("  " + " | ".join(row))
print(f"  Genel | XGB AUROC={roc_auc_score(y, tp['fraud_prob_xgb']):.4f}"
      f" AUPRC={average_precision_score(y, tp['fraud_prob_xgb']):.4f}"
      f" | GNN AUROC={roc_auc_score(y, tp['fraud_prob_gnn']):.4f}"
      f" AUPRC={average_precision_score(y, tp['fraud_prob_gnn']):.4f}")

# ── 2. Ham veri + koordinatlar ────────────────────────────────────
print("\n" + "=" * 70)
print("  2. MESAFE OLCUMU (musteri konumu <-> islem terminali konumu)")
print("=" * 70)
files = sorted(f for f in glob.glob(os.path.join(RAW, '*.pkl'))
               if not f.endswith('gang_profiles.pkl'))
df = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
print(f"  Ham islem: {len(df):,}  ({len(files)} gunluk dosya)")

# Profil koordinatlarini yeniden uret (generate_data.py ile ayni seed/mantik)
rs = np.random.RandomState  # noqa — acik olsun diye
np.random.seed(0)
cust_xy = np.empty((5000, 2))
for cid in range(5000):
    cust_xy[cid, 0] = np.random.uniform(0, 100)
    cust_xy[cid, 1] = np.random.uniform(0, 100)
    _ = np.random.uniform(5, 100)      # mean_amount (siradaki cekilisler korunmali)
    _ = np.random.uniform(0, 4)        # mean_nb_tx_per_day
np.random.seed(1)
term_xy = np.empty((10000, 2))
for tid in range(10000):
    term_xy[tid, 0] = np.random.uniform(0, 100)
    term_xy[tid, 1] = np.random.uniform(0, 100)

cid = df['CUSTOMER_ID'].astype(int).values
tid = df['TERMINAL_ID'].astype(int).values
dist = np.sqrt(((cust_xy[cid] - term_xy[tid]) ** 2).sum(axis=1))
df['dist'] = dist

def stats(name, d):
    if len(d) == 0:
        print(f"  {name:<26}: BOS")
        return
    q = np.percentile(d, [50, 90, 99])
    print(f"  {name:<26}: n={len(d):>7,}  median={q[0]:7.2f}  P90={q[1]:7.2f}"
          f"  P99={q[2]:7.2f}  max={d.max():7.2f}"
          f"  >48: {(d > 48).mean()*100:5.2f}%  >60: {(d > 60).mean()*100:5.2f}%"
          f"  >100: {(d > 100).mean()*100:5.2f}%")

fr, scen = df['TX_FRAUD'].values, df['TX_FRAUD_SCENARIO'].values
groups = [
    ('Normal (scenario=0)',      (fr == 0) & (scen == 0)),
    ('S1 fraud',                 (scen == 1)),
    ('S2 fraud',                 (scen == 2)),
    ('S3 fraud',                 (scen == 3)),
    ('S4 fraud',                 (scen == 4)),
    ('S5 fraud (TX_FRAUD=1)',    (scen == 5) & (fr == 1)),
    ('S5 isinma (TX_FRAUD=0)',   (scen == 5) & (fr == 0)),
]
print(f"\n  {'Grup':<26}  (tasarim: normal<=5+r toleransi, S5 birincil bant 12-48)")
for name, m in groups:
    stats(name, dist[m])

# S5 fraud tasarim bandi disinda kalanlar (fallback / isinlanma gostergesi)
s5f = dist[(scen == 5) & (fr == 1)]
print(f"\n  S5 fraud bant analizi: <12: {(s5f < 12).sum()} islem"
      f" | 12-48 (tasarim): {((s5f >= 12) & (s5f <= 48)).sum()}"
      f" | >48 (fallback/isinlanma): {(s5f > 48).sum()}"
      f" ({(s5f > 48).mean()*100:.1f}%)")

# Test donemi (gun>155) S5 fraud mesafeleri ayrica
test_m = df['TX_TIME_DAYS'].astype(int).values > 155
stats('S5 fraud (sadece TEST)', dist[(scen == 5) & (fr == 1) & test_m])

# ── 3. Mule reuse kontrolu (#4 dogrulamasi) ───────────────────────
print("\n" + "=" * 70)
print("  3. MULE REUSE KONTROLU (#4 — beklenti: 0 tekrar)")
print("=" * 70)
s5 = df[scen == 5]
gang_per_cust = s5.groupby(s5['CUSTOMER_ID'].astype(int))['GANG_ID'].nunique()
multi = gang_per_cust[gang_per_cust > 1]
print(f"  S5'e katilan musteri: {len(gang_per_cust):,}")
print(f"  >1 farkli S5 gang'inde gorulen musteri: {len(multi)}"
      f"  → %30 reuse {'CALISIYOR' if len(multi) > 0 else 'HIC CALISMAMIS (olu kod dogrulandi)'}")

gp_path = os.path.join(RAW, 'gang_profiles.pkl')
if os.path.exists(gp_path):
    gp = pd.read_pickle(gp_path)
    n4 = (gp['SCENARIO'] == 4).sum(); n5 = (gp['SCENARIO'] == 5).sum()
    print(f"  gang_profiles.pkl: {len(gp)} ag (S4={n4}, S5={n5})")

# ── 4. Etiket ezilme izleri ───────────────────────────────────────
print("\n" + "=" * 70)
print("  4. ETIKET EZILME IZLERI (S1'in S2/S3 tarafindan yutulmasi)")
print("=" * 70)
s2_gt220 = ((scen == 2) & (df['TX_AMOUNT'].values > 220)).sum()
s3_orig_gt220 = ((scen == 3) & (df['TX_AMOUNT'].values / 5 > 220)).sum()
print(f"  S2 etiketli & tutar>220 (S1 iken S2'ye ezilen)      : {s2_gt220}")
print(f"  S3 etiketli & orijinal tutar(>220*5) (S1->S3 ezilen): {s3_orig_gt220}")
print(f"  (S4/S5'in ezdigi S1/S2 islemler veride iz birakmaz — katalog: ~35)")

# ── 5. Test donemi senaryo sayilari (dokuman dogrulamasi) ─────────
print("\n" + "=" * 70)
print("  5. TEST DONEMI (gun>155) FRAUD SAYILARI (dokuman: 130/1469/689/168/79)")
print("=" * 70)
for sid in [1, 2, 3, 4, 5]:
    n = ((scen == sid) & (fr == 1) & test_m).sum()
    print(f"  S{sid}: {n:,}")
n_warm_test = ((scen == 5) & (fr == 0) & test_m).sum()
print(f"  S5 isinma (test, TX_FRAUD=0): {n_warm_test}")
print(f"  Test toplam satir: {test_m.sum():,}  (test_predictions.csv: {len(tp):,})")
print("\nBitti — hicbir dosya degistirilmedi.")
