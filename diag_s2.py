"""
Project Serpico — S2 Teşhis Scripti
GNN S2 AUROC 0.4418 neden? — 5 madde analiz
"""
import os, sys, gc, warnings, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

PROJECT_ROOT = r'C:\Users\atabe\Projects\Project_Serpico'
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
RAW_DIR       = os.path.join(PROJECT_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
CKPT_PATH     = os.path.join(PROJECT_ROOT, 'checkpoints', 'golden_test_best.pt')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SEP  = "=" * 60
SEP2 = "─" * 60

# ═══════════════════════════════════════════════════════════════
#  SETUP: veri + feature engineering (1 kez çalışır)
# ═══════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  SETUP: VERİ + FEATURE ENGINEERING")
print(f"{SEP}")
t_total = time.time()

files = sorted([f for f in os.listdir(RAW_DIR)
                if f.endswith('.pkl') and f != 'gang_profiles.pkl'])
print(f"  {len(files)} günlük dosya okunuyor...")
dfs = [pd.read_pickle(os.path.join(RAW_DIR, f)) for f in files]
df_raw = pd.concat(dfs, ignore_index=True)
del dfs; gc.collect()
print(f"  Toplam işlem: {len(df_raw):,}")

# Temporal maskeleri (train_golden_test.py ile aynı)
num_days  = df_raw['TX_TIME_DAYS'].max() + 1
train_end = int(num_days * 0.70)   # 128
val_end   = int(num_days * 0.85)   # 155

# Feature engineering (terminal_fraud_rate_7d/28d dahil)
from sentinel.feature_engineering import (
    engineer_edge_features, scale_features_train_only, ENGINEERED_FEATURES
)
from sentinel.node_features import compute_node_features
from sentinel.model import SentinelV3, SentinelV2
from sentinel.feature_engineering import _compute_terminal_fraud_rates
from torch_geometric.data import Data

print(f"\n  Feature engineering başlıyor...")
t_fe = time.time()
df = engineer_edge_features(df_raw.copy())
print(f"  Feature engineering süresi: {time.time()-t_fe:.1f}s")

# Feature engineering df'i TX_DATETIME'a göre sıralanmış ve reset_index(drop=True)
# Temporal maskeleri yeniden hesapla (sort sonrası sıra değişmiş olabilir)
train_mask = (df['TX_TIME_DAYS'] <= train_end).values
val_mask   = ((df['TX_TIME_DAYS'] > train_end) & (df['TX_TIME_DAYS'] <= val_end)).values
test_mask  = (df['TX_TIME_DAYS'] > val_end).values

print(f"  Train:{train_mask.sum():,}  Val:{val_mask.sum():,}  Test:{test_mask.sum():,}")

# Test predictions (GNN + XGB skorları)
test_pred = pd.read_csv(os.path.join(PROCESSED_DIR, 'test_predictions.csv'))

# terminal_fraud_rate'i test satırlarına ekle
test_tfr = df.loc[test_mask, ['TRANSACTION_ID',
                               'terminal_fraud_rate_7d',
                               'terminal_fraud_rate_28d']].reset_index(drop=True)
test_merged = test_pred.merge(
    test_tfr, on='TRANSACTION_ID', how='left'
)
nan_count = test_merged['terminal_fraud_rate_7d'].isna().sum()
print(f"  Merge NaN: {nan_count} (0 olmalı)")

# ═══════════════════════════════════════════════════════════════
#  ITEM 1: Days-Since-Compromise Analizi
# ═══════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  ITEM 1: DAYS-SINCE-COMPROMISE ANALİZİ")
print(f"{SEP}")

# Tüm S2 fraud (terminal, day) çiftleri — tüm dataset üzerinden
s2_days_df = df[
    (df['TX_FRAUD_SCENARIO'] == 2) & (df['TX_FRAUD'] == 1)
][['TERMINAL_ID', 'TX_TIME_DAYS']].drop_duplicates()

# Her terminal için fraud günleri seti → streak start sözlüğü
def build_streak_starts(days_list):
    """Her gün → kendi streak'inin başlangıç günü."""
    s = set(days_list)
    result = {}
    start = None
    for d in sorted(s):
        if d - 1 not in s:
            start = d
        result[d] = start
    return result

term_streak = {}
for tid, grp in s2_days_df.groupby('TERMINAL_ID'):
    term_streak[tid] = build_streak_starts(grp['TX_TIME_DAYS'].tolist())

# S2 test fraud'larına days_since_compromise ekle
s2_test_fraud = test_merged[
    (test_merged['TX_FRAUD_SCENARIO'] == 2) & (test_merged['TX_FRAUD'] == 1)
].copy()

dsc_vals = []
for _, row in s2_test_fraud.iterrows():
    streak = term_streak.get(int(row['TERMINAL_ID']), {})
    start  = streak.get(int(row['TX_TIME_DAYS']), None)
    dsc_vals.append(int(row['TX_TIME_DAYS']) - start if start is not None else -1)
s2_test_fraud['days_since_comp'] = dsc_vals

blind   = s2_test_fraud[s2_test_fraud['days_since_comp'].between(0, 6)]
visible = s2_test_fraud[s2_test_fraud['days_since_comp'] >= 7]

print(f"\n  Toplam S2 test fraud: {len(s2_test_fraud):,}")
print(f"  Kör pencere  (0-6 gün,  terminal_fraud_rate=0): {len(blind):,}"
      f"  ({len(blind)/max(1,len(s2_test_fraud))*100:.1f}%)")
print(f"  Görünür      (≥7 gün,   terminal_fraud_rate>0): {len(visible):,}"
      f"  ({len(visible)/max(1,len(s2_test_fraud))*100:.1f}%)")

# Tüm test negatifleri (per_scenario_metrics mantığı)
neg_gnn = test_pred.loc[test_pred['TX_FRAUD']==0, 'fraud_prob_gnn'].values
neg_xgb = test_pred.loc[test_pred['TX_FRAUD']==0, 'fraud_prob_xgb'].values

print(f"\n  {'Grup':<20} {'N':>6} {'GNN_AUROC':>10} {'XGB_AUROC':>10}"
      f" {'GNN_mean_fraud':>15} {'XGB_mean_fraud':>15}")
print(f"  {SEP2}")
for label, grp in [("Kör (<7g)", blind), ("Görünür (≥7g)", visible),
                    ("Tüm S2", s2_test_fraud)]:
    if len(grp) < 2:
        continue
    fg = grp['fraud_prob_gnn'].values
    fx = grp['fraud_prob_xgb'].values
    y  = np.concatenate([np.ones(len(fg)),   np.zeros(len(neg_gnn))])
    pg = np.concatenate([fg,                  neg_gnn])
    px = np.concatenate([fx,                  neg_xgb])
    try:
        ag = roc_auc_score(y, pg)
        ax = roc_auc_score(y, px)
    except Exception:
        ag = ax = float('nan')
    print(f"  {label:<20} {len(grp):>6} {ag:>10.4f} {ax:>10.4f}"
          f" {fg.mean():>15.4f} {fx.mean():>15.4f}")

print(f"\n  Referans — normal test ort. GNN: {neg_gnn.mean():.4f}  XGB: {neg_xgb.mean():.4f}")

# ═══════════════════════════════════════════════════════════════
#  ITEM 2: Post-Compromise Normal Analizi
# ═══════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  ITEM 2: POST-COMPROMISE NORMAL ANALİZİ")
print(f"{SEP}")

test_normals = test_merged[test_merged['TX_FRAUD'] == 0].copy()
print(f"\n  Normal test işlemlerinde terminal_fraud_rate_28d:")
print(f"    sıfır oranı : {(test_normals['terminal_fraud_rate_28d']==0).mean()*100:.1f}%")
print(f"    P95         : {test_normals['terminal_fraud_rate_28d'].quantile(0.95):.4f}")
print(f"    P99         : {test_normals['terminal_fraud_rate_28d'].quantile(0.99):.4f}")
print(f"    max         : {test_normals['terminal_fraud_rate_28d'].max():.4f}")

# P90=0 olduğundan > 0 ile böl: işlevsel karşılaştırma
high_fr = test_normals[test_normals['terminal_fraud_rate_28d'] > 0]
low_fr  = test_normals[test_normals['terminal_fraud_rate_28d'] == 0]

print(f"\n  {'Grup':<35} {'N':>8} {'GNN_ort':>10} {'GNN_P95':>10} {'XGB_ort':>10}")
print(f"  {SEP2}")
for lbl, grp in [("fraud_rate_28d > 0  (uyarılmış)", high_fr),
                  ("fraud_rate_28d = 0  (temiz)",     low_fr)]:
    if len(grp) == 0:
        print(f"  {lbl:<35} {'BOŞ':>8}")
        continue
    g_vals = grp['fraud_prob_gnn'].values
    x_vals = grp['fraud_prob_xgb'].values
    print(f"  {lbl:<35} {len(grp):>8,}"
          f" {g_vals.mean():>10.4f} {np.percentile(g_vals,95):>10.4f}"
          f" {x_vals.mean():>10.4f}")

delta_gnn = high_fr['fraud_prob_gnn'].mean() - low_fr['fraud_prob_gnn'].mean() if len(high_fr) and len(low_fr) else float('nan')
delta_xgb = high_fr['fraud_prob_xgb'].mean() - low_fr['fraud_prob_xgb'].mean() if len(high_fr) and len(low_fr) else float('nan')
print(f"\n  GNN Δ(uyarılmış − temiz): {delta_gnn:+.4f}")
print(f"  XGB Δ(uyarılmış − temiz): {delta_xgb:+.4f}")
print(f"  → GNN artış {'VAR (+)' if delta_gnn > 0.001 else 'YOK / ÇOK KÜÇÜK'}")

# ═══════════════════════════════════════════════════════════════
#  ITEM 3: Spearman Korelasyon
# ═══════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  ITEM 3: SPEARMAN KORELASYON (GNN / XGB ↔ terminal_fraud_rate)")
print(f"{SEP}")

print(f"\n  [Tüm test işlemleri, N={len(test_merged):,}]")
for feat in ['terminal_fraud_rate_7d', 'terminal_fraud_rate_28d']:
    vals = test_merged[feat].fillna(0).values
    r_g, p_g = spearmanr(vals, test_merged['fraud_prob_gnn'].values)
    r_x, p_x = spearmanr(vals, test_merged['fraud_prob_xgb'].values)
    flag = "*** TERS (-) — model özelliği yanlış yönde kullanıyor" if r_g < -0.01 else "OK (+)"
    print(f"\n  {feat}:")
    print(f"    GNN: ρ={r_g:+.4f}  p={p_g:.2e}  → {flag}")
    print(f"    XGB: ρ={r_x:+.4f}  p={p_x:.2e}")

print(f"\n  [Sadece S2 işlemleri (fraud+normal), N senaryo=2: "
      f"{(test_merged['TX_FRAUD_SCENARIO']==2).sum():,}]")
s2_all_merged = test_merged[test_merged['TX_FRAUD_SCENARIO'] == 2]
for feat in ['terminal_fraud_rate_7d', 'terminal_fraud_rate_28d']:
    vals = s2_all_merged[feat].fillna(0).values
    r_g, p_g = spearmanr(vals, s2_all_merged['fraud_prob_gnn'].values)
    r_x, p_x = spearmanr(vals, s2_all_merged['fraud_prob_xgb'].values)
    print(f"  {feat}: GNN ρ={r_g:+.4f}  XGB ρ={r_x:+.4f}")

# S2 fraud'ları içinde: yüksek fraud_rate vs düşük fraud_rate GNN skoru
print(f"\n  S2 fraud'larda terminal_fraud_rate_28d'ye göre GNN skoru:")
s2_f = test_merged[(test_merged['TX_FRAUD_SCENARIO']==2) & (test_merged['TX_FRAUD']==1)].copy()
q = s2_f['terminal_fraud_rate_28d'].quantile(0.5)
hi = s2_f[s2_f['terminal_fraud_rate_28d'] >= q]
lo = s2_f[s2_f['terminal_fraud_rate_28d'] <  q]
print(f"    terminal_fraud_rate_28d ≥ median ({q:.4f}): GNN mean={hi['fraud_prob_gnn'].mean():.4f}  N={len(hi)}")
print(f"    terminal_fraud_rate_28d <  median:          GNN mean={lo['fraud_prob_gnn'].mean():.4f}  N={len(lo)}")
print(f"    → GNN HIGH > LOW?: {hi['fraud_prob_gnn'].mean() > lo['fraud_prob_gnn'].mean()}")

# ═══════════════════════════════════════════════════════════════
#  ITEM 5: Scaler Kontrolü
# ═══════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  ITEM 5: SCALER KONTROL")
print(f"{SEP}")

scaler_check = StandardScaler()
train_feats_raw = df.loc[train_mask, ['terminal_fraud_rate_7d', 'terminal_fraud_rate_28d']].values
test_feats_raw  = df.loc[test_mask,  ['terminal_fraud_rate_7d', 'terminal_fraud_rate_28d']].values

scaler_check.fit(train_feats_raw)
test_z = scaler_check.transform(test_feats_raw)

print(f"\n  {'Özellik':<30} {'Train_mean':>12} {'Train_std':>10}"
      f" {'Train_nonzero':>14} {'Test_maxZ':>10} {'|Z|>5 sayı':>12}")
print(f"  {SEP2}")
for i, feat in enumerate(['terminal_fraud_rate_7d', 'terminal_fraud_rate_28d']):
    tr = train_feats_raw[:, i]
    tz = test_z[:, i]
    extreme = (np.abs(tz) > 5).sum()
    print(f"  {feat:<30} {tr.mean():>12.5f} {tr.std():>10.5f}"
          f" {(tr>0).mean()*100:>13.1f}% {tz.max():>10.2f} {extreme:>12,}")

# GATv2 için dikkat eşiği
print(f"\n  GATv2 attention eşiği: |z|>10 kritik kabul")
for i, feat in enumerate(['terminal_fraud_rate_7d', 'terminal_fraud_rate_28d']):
    tz = test_z[:, i]
    n10 = (np.abs(tz) > 10).sum()
    print(f"    {feat}: |z|>10 = {n10:,}  ({n10/len(tz)*100:.2f}%)")

# ═══════════════════════════════════════════════════════════════
#  ITEM 4: Val S2 AUROC — Checkpoint ile Inference
# ═══════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  ITEM 4: VAL S2 AUROC (Checkpoint inference)")
print(f"{SEP}")

# Scale features (train-only fit)
scaled_feats, _ = scale_features_train_only(df, train_mask, ENGINEERED_FEATURES)

# Node features
num_customers = int(df['CUSTOMER_ID'].max()) + 1
num_terminals = int(df['TERMINAL_ID'].max()) + 1
node_feats = compute_node_features(df, train_mask, num_customers, num_terminals)

# Graf oluştur (build_graph mantığı, train_golden_test.py ile aynı)
src = torch.tensor(df['CUSTOMER_ID'].values, dtype=torch.long)
tgt = torch.tensor(df['TERMINAL_ID'].values + num_customers, dtype=torch.long)
edge_index = torch.stack([src, tgt], dim=0)
edge_attr  = torch.tensor(scaled_feats, dtype=torch.float)
y_all      = torch.tensor(df['TX_FRAUD'].values, dtype=torch.long)

gdata = Data(
    x         = node_feats,
    edge_index = edge_index,
    edge_attr  = edge_attr,
    y          = y_all,
    num_nodes  = node_feats.shape[0],
)
gdata.mp_edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
gdata.mp_edge_attr  = torch.cat([edge_attr,  edge_attr], dim=0)
gdata = gdata.to(DEVICE)

# Checkpoint'i once yukle => gercek edge_feat_dim'i cikar
ckpt         = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
ckpt_cfg     = ckpt['config']
ckpt_dim     = ckpt_cfg['edge_feat_dim']            # 14 — egitimde kullanilan boyut
ckpt_feats   = ENGINEERED_FEATURES[:ckpt_dim]       # ilk 14 ozellik
print(f"  Checkpoint: epoch={ckpt['epoch']}  val_auprc={ckpt['val_auprc']:.4f}  edge_feat_dim={ckpt_dim}")
print(f"  ENGINEERED_FEATURES simdi {len(ENGINEERED_FEATURES)} — inference icin ilk {ckpt_dim} kullaniliyor")

# Edge ozellikleri checkpoint boyutuna gore yeniden olcekle
scaled_feats_ckpt, _ = scale_features_train_only(df, train_mask, ckpt_feats)
edge_attr_ckpt = torch.tensor(scaled_feats_ckpt, dtype=torch.float).to(DEVICE)
gdata.edge_attr      = edge_attr_ckpt
gdata.mp_edge_attr   = torch.cat([edge_attr_ckpt, edge_attr_ckpt], dim=0)

# Checkpoint all-SAGEConv (SentinelV2 mimarisi) — GATv2 yok
model = SentinelV2(
    node_feat_dim   = 5,
    hidden_channels = ckpt_cfg.get('hidden_channels', 128),
    edge_feat_dim   = ckpt_dim,
    out_channels    = 2,
    dropout_rate    = ckpt_cfg.get('dropout', 0.40),
).to(DEVICE)

model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"  Checkpoint yuklendi (SentinelV2/all-SAGE) — edge_feat_dim={ckpt_dim}")

# Val inference (train_sentinel'daki doğrulama adımıyla birebir aynı)
val_edge_idx  = edge_index[:, val_mask].to(DEVICE)
val_edge_feat = edge_attr_ckpt[val_mask]     # checkpoint boyutu (ckpt_dim)

with torch.no_grad():
    # SentinelV2: (x, edge_index, edge_label_index, edge_features)
    # mp_edge_index (cift yonlu) SAGE icin kullanilir
    val_out   = model(
        gdata.x, gdata.mp_edge_index,
        val_edge_idx, val_edge_feat,
    )
    val_probs = F.softmax(val_out, dim=-1)[:, 1].cpu().numpy()

val_labels    = df.loc[val_mask, 'TX_FRAUD'].values
val_scenarios = df.loc[val_mask, 'TX_FRAUD_SCENARIO'].values

val_overall_auroc = roc_auc_score(val_labels, val_probs)
val_overall_auprc = average_precision_score(val_labels, val_probs)
print(f"\n  Val Genel  AUROC: {val_overall_auroc:.4f}  AUPRC: {val_overall_auprc:.4f}")

# per_scenario_metrics mantığı: normal + Si fraud
print(f"\n  {'Senaryo':<25} {'AUROC':>8} {'AUPRC':>8} {'N_fraud':>8}")
print(f"  {SEP2}")
scenario_names = {1:"S1 (Yüksek Tutar)", 2:"S2 (Comp.Terminal)",
                  3:"S3 (Hesap Çalma)", 4:"S4 (Organize Çete)", 5:"S5 (Kurye Ağı)"}
for sid, sname in scenario_names.items():
    mask = (val_labels == 0) | ((val_scenarios == sid) & (val_labels == 1))
    ys  = val_labels[mask]
    ps  = val_probs[mask]
    npos = int(ys.sum())
    if npos < 2:
        print(f"  {sname:<25} {'N/A':>8} {'N/A':>8} {npos:>8}")
        continue
    try:
        au  = roc_auc_score(ys, ps)
        ap  = average_precision_score(ys, ps)
        print(f"  {sname:<25} {au:>8.4f} {ap:>8.4f} {npos:>8,}")
    except Exception as e:
        print(f"  {sname:<25} ERR: {e}")

print(f"\n  [VAL S2 karşılaştırması]")
val_s2_mask = (val_labels == 0) | ((val_scenarios == 2) & (val_labels == 1))
ys2 = val_labels[val_s2_mask]
ps2 = val_probs[val_s2_mask]
val_s2_auroc = roc_auc_score(ys2, ps2)
print(f"  Val  S2 AUROC : {val_s2_auroc:.4f}")
print(f"  Test S2 AUROC : 0.4418  (kullanıcı tarafından raporlandı)")
if val_s2_auroc > 0.60 and val_s2_auroc - 0.4418 > 0.10:
    print(f"  → Fark büyük ({val_s2_auroc-0.4418:+.4f}): GENELLEMESİZLİK şüphesi")
elif val_s2_auroc < 0.55:
    print(f"  → Val da düşük: CHECKPOINT SEÇİMİ sorunu (S2 val AUPRC'si şişmiş değil)")
else:
    print(f"  → Yorumlama için fark: {val_s2_auroc-0.4418:+.4f}")

# ─── Özet ───────────────────────────────────────────────────
print(f"\n{'█' * 60}")
print("  TEŞHİS TAMAMLANDI")
print(f"  Toplam süre: {(time.time()-t_total)/60:.1f} dk")
print(f"{'█' * 60}\n")
