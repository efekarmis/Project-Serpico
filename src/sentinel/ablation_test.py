"""
Project Serpico — Ablasyon Testi: Topolojik Özellik İzolasyonu
=============================================================

⚠️  UYARI: Bu test 7 Haziran 2026'da ENGINEERED_FEATURES 16 özellikli haldeyken
    çalıştırıldı. Sonuçlar docs/findings/ablation_topolojik_izolasyon.md'de
    belgelendi. ENGINEERED_FEATURES artık 13 özelliğe düşürüldüğü için bu dosyayı
    tekrar çalıştırırsan Config A = Config C olur, karşılaştırma anlamlı olmaz.
    Tarihsel referans olarak saklanmaktadır.

Hipotez: GNN'in XGBoost üzerindeki avantajının kaynağını ölçmek.
Soru:    Avantaj bipartite mesaj iletiminden mi, yoksa eksplisit
         topolojik edge feature'lardan mı geliyor?

Konfigürasyonlar:
  A) Baseline          — 16 edge feat (her ikisine de, mevcut hali)
  B) Temiz XGBoost     — XGB: 13 feat | GNN: 16 feat (sadece XGB'den çıkarıldı)
  C) Temiz Karşılaştırma — XGB: 13 feat | GNN: 13 feat (her ikisinden de çıkarıldı)

Çıkarılan 3 topolojik özellik (TOPO_FEATURES):
  - terminal_tx_freq_1d          → Gang terminal degree spike taşıyor
  - customer_unique_terminals_7d → S5 imzası, Blueprint'e göre XGBoost'a verilmemeli
  - terminal_unique_customers_7d → S4 imzası, Blueprint'e göre XGBoost'a verilmemeli

Eğitim planı (verimlilik):
  - XGBoost × 2: XGB_A (16-feat), XGB_BC (13-feat, B ve C paylaşır)
  - GNN     × 2: GNN_AB (16-feat, A ve B paylaşır), GNN_C (13-feat, C için)

Beklenen sonuç yorumları:
  A → B: XGB metrikleri düşerse   → topo özellikler XGBoost'u güçlendiriyordu
  A → C: GNN metrikleri düşerse   → GNN avantajı edge feature'dan geliyordu
  Config C'de GNN >> XGB          → avantaj bipartite mesaj iletiminden geliyor ✓

Çıktı: S4 ve S5 için AUROC + AP, 3-way karşılaştırma tablosu
"""

import os
import sys
import gc
import copy
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingWarmRestarts
from torch_geometric.data import Data
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings('ignore')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from sentinel.feature_engineering import (
    engineer_edge_features,
    scale_features_train_only,
    ENGINEERED_FEATURES,
)
from sentinel.node_features import compute_node_features
from sentinel.model import SentinelV3
from sentinel.loss_functions import FocalLoss

# ── Sabitler ──
RAW_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED    = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Özellik kümeleri ──
TOPO_FEATURES = [
    'terminal_tx_freq_1d',             # Gang terminal degree spike
    'customer_unique_terminals_7d',    # S5 imzası — Blueprint ihlali
    'terminal_unique_customers_7d',    # S4 imzası — Blueprint ihlali
]
FEATURES_FULL  = ENGINEERED_FEATURES                                          # 16 özellik
FEATURES_CLEAN = [f for f in ENGINEERED_FEATURES if f not in TOPO_FEATURES]  # 13 özellik

# scaled_full'dan 13-özellik dilimi için sütun indeksleri
# StandardScaler sütun-bağımsız çalıştığından dilimleme = ayrı ölçeklemeyle eşdeğer
CLEAN_INDICES = [FEATURES_FULL.index(f) for f in FEATURES_CLEAN]

SCENARIO_NAMES = {
    4: "S4 (Organize Çete)",
    5: "S5 (Kurye Ağı)",
}


# ═══════════════════════════════════════════════════════════════
#  1. VERİ YÜKLEME
# ═══════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    files = sorted(
        f for f in os.listdir(RAW_DIR)
        if f.endswith('.pkl') and f != 'gang_profiles.pkl'
    )
    df = pd.concat(
        [pd.read_pickle(os.path.join(RAW_DIR, f)) for f in files],
        ignore_index=True,
    )
    del files; gc.collect()
    print(f"  Yüklendi: {len(df):,} işlem | fraud oranı: {df.TX_FRAUD.mean()*100:.2f}%")
    return df


# ═══════════════════════════════════════════════════════════════
#  2. TEMEL VERİ HAZIRLAMA — tüm config'ler için bir kez çalışır
# ═══════════════════════════════════════════════════════════════

def prepare_base_data(df: pd.DataFrame):
    """
    Feature engineering → temporal split → ölçekleme.

    scaled_full  (N, 16): tüm özellikler
    scaled_clean (N, 13): 3 topo özellik çıkarılmış
      → StandardScaler sütun-bağımsız olduğundan dilimleme güvenlidir.

    Returns
    -------
    df, scaled_full, scaled_clean, node_feats,
    train_mask, val_mask, test_mask,
    num_customers, num_terminals, test_meta, fraud_scenarios
    """
    print("\n[Adım 2] Feature Engineering + Temporal Split...")
    df = engineer_edge_features(df)

    df['TX_TIME_DAYS'] = df['TX_TIME_DAYS'].astype(int)
    num_days  = df['TX_TIME_DAYS'].max() + 1
    train_end = int(num_days * 0.70)
    val_end   = int(num_days * 0.85)

    train_mask = (df['TX_TIME_DAYS'] <= train_end).values
    val_mask   = ((df['TX_TIME_DAYS'] > train_end) &
                  (df['TX_TIME_DAYS'] <= val_end)).values
    test_mask  = (df['TX_TIME_DAYS'] > val_end).values

    print(f"  Split  → train: {train_mask.sum():,} | "
          f"val: {val_mask.sum():,} | test: {test_mask.sum():,}")

    # Tüm 16 özelliği train-only fit ile ölçekle
    scaled_full, _ = scale_features_train_only(df, train_mask, FEATURES_FULL)
    # 13-özellik dilimi — ayrı ölçeklemeyle matematiksel eşdeğer
    scaled_clean = scaled_full[:, CLEAN_INDICES]
    print(f"  Ölçekleme → full: {scaled_full.shape} | clean: {scaled_clean.shape}")

    num_customers = int(df['CUSTOMER_ID'].max()) + 1
    num_terminals = int(df['TERMINAL_ID'].max()) + 1

    node_feats = compute_node_features(df, train_mask, num_customers, num_terminals)

    meta_cols = [
        'TRANSACTION_ID', 'CUSTOMER_ID', 'TERMINAL_ID',
        'TX_FRAUD', 'TX_FRAUD_SCENARIO', 'GANG_ID',
        'TX_AMOUNT', 'TX_TIME_DAYS',
    ]
    test_meta       = df.loc[test_mask, meta_cols].reset_index(drop=True)
    fraud_scenarios = df['TX_FRAUD_SCENARIO'].values

    return (df, scaled_full, scaled_clean, node_feats,
            train_mask, val_mask, test_mask,
            num_customers, num_terminals, test_meta, fraud_scenarios)


# ═══════════════════════════════════════════════════════════════
#  3. XGBOOST EĞİTİMİ — özellik boyutuna göre otomatik uyum
# ═══════════════════════════════════════════════════════════════

def run_xgboost(df: pd.DataFrame,
                scaled_edge_feats: np.ndarray,
                node_feats: torch.Tensor,
                train_mask: np.ndarray,
                test_mask: np.ndarray,
                num_customers: int,
                label: str) -> np.ndarray:
    """
    XGBoost eğitimi + test tahmini.

    Girdi boyutu (scaled_edge_feats sütun sayısı):
      16 → Config A baseline
      13 → Config B/C (topo özellikler çıkarılmış)

    Feature matrisi: edge_feats ⊕ source_node(5) ⊕ target_node(5)
    """
    from xgboost import XGBClassifier

    node_np   = node_feats.numpy()
    src_feats = node_np[:num_customers][df['CUSTOMER_ID'].values]
    tgt_feats = node_np[num_customers:][df['TERMINAL_ID'].values]

    X_all = np.hstack([scaled_edge_feats, src_feats, tgt_feats])
    y_all = df['TX_FRAUD'].values

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test           = X_all[test_mask]

    n_neg, n_pos = (y_train == 0).sum(), max(1, (y_train == 1).sum())

    t0 = time.time()
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        scale_pos_weight=n_neg / n_pos,
        eval_metric='aucpr', use_label_encoder=False,
        random_state=SEED, n_jobs=-1, tree_method='hist',
    )
    xgb.fit(X_train, y_train, verbose=False)
    probs = xgb.predict_proba(X_test)[:, 1]

    print(f"  XGB [{label}] | {scaled_edge_feats.shape[1]} edge feat | "
          f"{time.time() - t0:.1f}s")

    del X_all, X_train, X_test; gc.collect()
    return probs


# ═══════════════════════════════════════════════════════════════
#  4. GRAF OLUŞTURMA — kenar özellik boyutuna göre esnek
# ═══════════════════════════════════════════════════════════════

def build_graph(df: pd.DataFrame,
                scaled_edge_feats: np.ndarray,
                node_feats: torch.Tensor,
                train_mask: np.ndarray,
                val_mask: np.ndarray,
                test_mask: np.ndarray,
                num_customers: int,
                fraud_scenarios: np.ndarray = None) -> Data:
    """
    Bipartite PyG Data nesnesi. scaled_edge_feats boyutu esnek:
      (N, 16) → Config A/B GNN
      (N, 13) → Config C GNN

    Düğüm indeksleme:
      [0, num_customers)         → müşteriler
      [num_customers, num_nodes) → terminaller
    """
    src = torch.tensor(df['CUSTOMER_ID'].values, dtype=torch.long)
    tgt = torch.tensor(df['TERMINAL_ID'].values + num_customers, dtype=torch.long)
    edge_index = torch.stack([src, tgt], dim=0)

    edge_attr = torch.tensor(scaled_edge_feats, dtype=torch.float)
    y         = torch.tensor(df['TX_FRAUD'].values, dtype=torch.long)

    data = Data(
        x=node_feats, edge_index=edge_index,
        edge_attr=edge_attr, y=y,
        num_nodes=node_feats.shape[0],
    )
    data.train_mask = torch.tensor(train_mask)
    data.val_mask   = torch.tensor(val_mask)
    data.test_mask  = torch.tensor(test_mask)

    # S4/S5 fraud kenarlarına 2x kayıp ağırlığı
    if fraud_scenarios is not None:
        ew = torch.ones(len(fraud_scenarios), dtype=torch.float)
        boost = (
            ((fraud_scenarios == 4) | (fraud_scenarios == 5)) &
            (df['TX_FRAUD'].values == 1)
        )
        ew[boost] = 2.0
        data.edge_weight = ew

    # Çift yönlü mesaj iletimi (SAGE katmanı için)
    # Orijinal: Müşteri → Terminal
    # Ters:     Terminal → Müşteri (ekleniyor)
    rev              = edge_index.flip(0)
    data.mp_edge_index = torch.cat([edge_index, rev], dim=1)
    data.mp_edge_attr  = torch.cat([edge_attr, edge_attr], dim=0)

    n_feat = scaled_edge_feats.shape[1]
    print(f"  Graf → {data.num_nodes:,} düğüm | "
          f"{edge_index.shape[1]:,} kenar | {n_feat} edge feat")
    return data


# ═══════════════════════════════════════════════════════════════
#  5. GNN EĞİTİMİ — edge_feat_dim parametresi mimariyi belirler
# ═══════════════════════════════════════════════════════════════

def train_gnn(graph_data: Data, edge_feat_dim: int, label: str) -> SentinelV3:
    """
    SentinelV3 full-graph eğitimi.

    edge_feat_dim değiştikçe değişen mimari unsurları:
      - GATv2Conv.edge_dim  (attention hesabında kenar boyutu)
      - MLP giriş boyutu    (128 + 128 + edge_feat_dim)

    Eğitim hiperparametreleri orijinal train_golden_test.py ile aynı.
    """
    print(f"\n  GNN [{label}] | edge_feat_dim={edge_feat_dim} | cihaz={DEVICE}")
    graph_data = graph_data.to(DEVICE)

    model = SentinelV3(
        node_feat_dim=5,
        hidden_channels=128,
        edge_feat_dim=edge_feat_dim,   # ← burası değişiyor (16 veya 13)
        out_channels=2,
        dropout_rate=0.20,
        num_heads=4,
    ).to(DEVICE)

    n0    = (graph_data.y == 0).sum().item()
    n1    = max(1, (graph_data.y == 1).sum().item())
    alpha = torch.tensor([1.0, n0 / n1], dtype=torch.float).to(DEVICE)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)

    # Warmup(10) + CosineWarmRestarts(T0=30, Tmult=2) — orijinal ile aynı
    WARMUP    = 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.02, total_iters=WARMUP),
            CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-5),
        ],
        milestones=[WARMUP],
    )

    train_idx = graph_data.train_mask.nonzero(as_tuple=True)[0]
    val_idx   = graph_data.val_mask.nonzero(as_tuple=True)[0]
    val_eidx  = graph_data.edge_index[:, val_idx]
    val_efeat = graph_data.edge_attr[val_idx]
    val_labs  = graph_data.y[val_idx]

    EDGE_BATCH   = 65_536
    NUM_EPOCHS   = 150
    PATIENCE     = 50
    DROP_EDGE_P  = 0.15

    total_train    = len(train_idx)
    n_edge_batches = (total_train + EDGE_BATCH - 1) // EDGE_BATCH
    best_val       = 0.0
    best_wts       = copy.deepcopy(model.state_dict())
    no_improve     = 0

    print(f"    Train kenarı: {total_train:,} | {n_edge_batches} batch/epoch")
    t0 = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        # ── Eğitim ──
        model.train()
        total_loss = 0.0
        perm = torch.randperm(total_train, device=DEVICE)

        # DropEdge: her epoch farklı graf yapısı görür (genelleme ↑)
        mp_edges = graph_data.mp_edge_index
        if DROP_EDGE_P > 0:
            keep_mask    = torch.rand(mp_edges.shape[1], device=DEVICE) > DROP_EDGE_P
            mp_edges_ep  = mp_edges[:, keep_mask]
        else:
            mp_edges_ep  = mp_edges

        for start in range(0, total_train, EDGE_BATCH):
            batch_idx = train_idx[perm[start: start + EDGE_BATCH]]
            b_eidx    = graph_data.edge_index[:, batch_idx]
            b_efeat   = graph_data.edge_attr[batch_idx]
            b_labs    = graph_data.y[batch_idx]

            optimizer.zero_grad()
            out = model(
                graph_data.x,
                graph_data.edge_index,
                b_eidx, b_efeat,
                edge_attr=graph_data.edge_attr,
                mp_edge_index=mp_edges_ep,
            )

            if hasattr(graph_data, 'edge_weight'):
                bw   = graph_data.edge_weight[batch_idx].to(DEVICE)
                loss = (F.cross_entropy(out, b_labs, reduction='none') * bw).mean()
            else:
                loss = criterion(out, b_labs)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        # ── Validasyon ──
        model.eval()
        with torch.no_grad():
            val_out = model(
                graph_data.x, graph_data.edge_index,
                val_eidx, val_efeat,
                edge_attr=graph_data.edge_attr,
                mp_edge_index=graph_data.mp_edge_index,
            )
        val_probs = F.softmax(val_out, dim=-1)[:, 1].cpu().numpy()
        val_auprc = average_precision_score(val_labs.cpu().numpy(), val_probs)
        scheduler.step()

        if val_auprc > best_val:
            best_val   = val_auprc
            best_wts   = copy.deepcopy(model.state_dict())
            no_improve = 0
            print(f"    Epoch {epoch:03d} ★ Val AUPRC={val_auprc:.4f} "
                  f"| LR={optimizer.param_groups[0]['lr']:.6f}")
        else:
            no_improve += 1
            if epoch % 20 == 0:
                print(f"    Epoch {epoch:03d}   Val AUPRC={val_auprc:.4f} "
                      f"| no_improve={no_improve}")

        if no_improve >= PATIENCE:
            print(f"    Early stop @ epoch {epoch}")
            break

    elapsed = time.time() - t0
    print(f"  GNN [{label}] | {elapsed/60:.1f} dk | best AUPRC={best_val:.4f}")
    model.load_state_dict(best_wts)
    return model


# ═══════════════════════════════════════════════════════════════
#  6. FULL-GRAPH INFERENCE
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def infer_gnn(model: SentinelV3, graph_data: Data) -> np.ndarray:
    """Test seti için olasılık tahminleri. OOM durumunda CPU'ya düşer."""
    model.eval()
    test_mask = graph_data.test_mask
    t_eidx    = graph_data.edge_index[:, test_mask]
    t_efeat   = graph_data.edge_attr[test_mask]

    try:
        logits, _ = model(
            graph_data.x, graph_data.edge_index,
            t_eidx, t_efeat,
            edge_attr=graph_data.edge_attr,
            mp_edge_index=graph_data.mp_edge_index,
            return_embeddings=True,
        )
    except RuntimeError as e:
        if 'out of memory' not in str(e).lower():
            raise
        torch.cuda.empty_cache()
        model       = model.cpu()
        graph_data  = graph_data.cpu()
        t_eidx      = graph_data.edge_index[:, graph_data.test_mask]
        t_efeat     = graph_data.edge_attr[graph_data.test_mask]
        logits, _   = model(
            graph_data.x, graph_data.edge_index,
            t_eidx, t_efeat,
            edge_attr=graph_data.edge_attr,
            mp_edge_index=graph_data.mp_edge_index,
            return_embeddings=True,
        )

    return F.softmax(logits.cpu(), dim=-1)[:, 1].numpy()


# ═══════════════════════════════════════════════════════════════
#  7. SENARYO BAZLI METRİKLER
# ═══════════════════════════════════════════════════════════════

def per_scenario_metrics(y_true: np.ndarray,
                         y_prob: np.ndarray,
                         scenarios: np.ndarray) -> dict:
    """
    S4 ve S5 için ayrı AUROC + AP.
    Alt küme: normal işlemler (TX_FRAUD=0) + ilgili senaryonun fraud'ları.
    """
    results = {}
    for sid in [4, 5]:
        mask  = (y_true == 0) | ((scenarios == sid) & (y_true == 1))
        y_sub = y_true[mask]
        p_sub = y_prob[mask]
        n_pos = int(y_sub.sum())

        if n_pos < 2:
            results[sid] = {'auroc': None, 'ap': None, 'n': n_pos}
            continue

        results[sid] = {
            'auroc': roc_auc_score(y_sub, p_sub),
            'ap':    average_precision_score(y_sub, p_sub),
            'n':     n_pos,
        }
    return results


# ═══════════════════════════════════════════════════════════════
#  8. ABLASYON KARŞILAŞTIRMA TABLOSU
# ═══════════════════════════════════════════════════════════════

def print_ablation_table(all_results: dict) -> None:
    """
    all_results: {
      'A': {'xgb': {4: {auroc, ap, n}, 5: ...}, 'gnn': {...}},
      'B': {...},
      'C': {...},
    }
    """
    configs = [
        ('A', 'Baseline  (XGB:16 / GNN:16)'),
        ('B', 'Temiz XGB (XGB:13 / GNN:16)'),
        ('C', 'Temiz Karş.(XGB:13 / GNN:13)'),
    ]

    print("\n" + "█" * 96)
    print("  ★ ABLASYON TABLOSU — XGBoost vs GNN (S4 ve S5)")
    print("  Çıkarılan özellikler: terminal_tx_freq_1d | "
          "customer_unique_terminals_7d | terminal_unique_customers_7d")
    print("█" * 96)

    def fmt(v: float | None) -> str:
        return f"{v:.4f}" if v is not None else "  N/A "

    for sid, sname in SCENARIO_NAMES.items():
        print(f"\n  ── {sname} ──")
        hdr = (f"  {'Konfigürasyon':<32} │"
               f" {'XGB AUROC':>10} │ {'GNN AUROC':>10} │ {'ΔAUROC':>8} │"
               f" {'XGB AP':>8} │ {'GNN AP':>8} │ {'ΔAP':>7} │ {'N':>5}")
        print(hdr)
        print("  " + "─" * 92)

        for cfg_key, cfg_desc in configs:
            r  = all_results.get(cfg_key, {})
            xr = r.get('xgb', {}).get(sid, {})
            gr = r.get('gnn', {}).get(sid, {})

            xa, ga = xr.get('auroc'), gr.get('auroc')
            xp, gp = xr.get('ap'),    gr.get('ap')
            n      = xr.get('n', 0)

            d_auroc = f"{ga - xa:+.4f}" if (xa and ga) else "     —"
            d_ap    = f"{gp - xp:+.4f}" if (xp and gp) else "     —"

            print(f"  {cfg_desc:<32} │"
                  f" {fmt(xa):>10} │ {fmt(ga):>10} │ {d_auroc:>8} │"
                  f" {fmt(xp):>8} │ {fmt(gp):>8} │ {d_ap:>7} │ {n:>5}")

    print("\n  " + "─" * 92)
    print("  Yorum Rehberi:")
    print("    A → B : XGB metrikleri düşerse → topo özellikler XGBoost'u güçlendiriyordu")
    print("    A → C : GNN metrikleri düşerse → GNN avantajı edge feature'dan geliyordu")
    print("    C'de ΔAUROC > 0 → avantaj bipartite mesaj iletiminden geliyor ✓")
    print("    C'de ΔAUROC ≈ 0 → GNN avantajı tamamen edge feature'dan geliyordu ✗")
    print("█" * 96)


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n" + "█" * 60)
    print("  PROJECT SERPICO — ABLASYON TESTİ")
    print("  Topolojik Özellik İzolasyonu: 3 Konfigürasyon")
    print("█" * 60)
    print(f"  Cihaz          : {DEVICE}")
    print(f"  FEATURES_FULL  : {len(FEATURES_FULL)} özellik")
    print(f"  FEATURES_CLEAN : {len(FEATURES_CLEAN)} özellik")
    print(f"  Çıkarılanlar   : {TOPO_FEATURES}")
    t_total = time.time()

    # ──────────────────────────────────────────────────────────
    #  Ortak: Veri yükleme + hazırlama (bir kez)
    # ──────────────────────────────────────────────────────────
    print("\n[Adım 1] Ham veri yükleniyor...")
    df_raw = load_data()

    (df, scaled_full, scaled_clean, node_feats,
     train_mask, val_mask, test_mask,
     num_customers, num_terminals, test_meta,
     fraud_scenarios) = prepare_base_data(df_raw)
    del df_raw; gc.collect()

    y_test    = test_meta['TX_FRAUD'].values
    scenarios = test_meta['TX_FRAUD_SCENARIO'].values
    all_results = {}

    # ──────────────────────────────────────────────────────────
    #  KONFİGÜRASYON A — Baseline (16 feature, her ikisine)
    # ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  KONFİGÜRASYON A — Baseline (XGB:16 / GNN:16)")
    print("=" * 60)

    # XGBoost A: 16 feature
    xgb_a_probs = run_xgboost(
        df, scaled_full, node_feats,
        train_mask, test_mask, num_customers, label='A (16-feat)',
    )

    # GNN A/B: 16 feature — Config B de bu modeli kullanır
    print("\n  Graf oluşturuluyor (16-feat)...")
    graph_16 = build_graph(
        df, scaled_full, node_feats,
        train_mask, val_mask, test_mask,
        num_customers, fraud_scenarios,
    )
    model_ab = train_gnn(graph_16, edge_feat_dim=len(FEATURES_FULL), label='A/B')
    gnn_ab_probs = infer_gnn(model_ab, graph_16)

    all_results['A'] = {
        'xgb': per_scenario_metrics(y_test, xgb_a_probs, scenarios),
        'gnn': per_scenario_metrics(y_test, gnn_ab_probs, scenarios),
    }
    print("  [A] Metrikler hesaplandı ✓")

    # ──────────────────────────────────────────────────────────
    #  KONFİGÜRASYON B — Temiz XGBoost (XGB:13 / GNN:16)
    #  GNN yeniden eğitilmez — Config A modeli kullanılır
    # ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  KONFİGÜRASYON B — Temiz XGBoost (XGB:13 / GNN:16)")
    print("=" * 60)

    # XGBoost B/C: 13 feature (Config C de bu modeli kullanır)
    xgb_bc_probs = run_xgboost(
        df, scaled_clean, node_feats,
        train_mask, test_mask, num_customers, label='B/C (13-feat)',
    )

    all_results['B'] = {
        'xgb': per_scenario_metrics(y_test, xgb_bc_probs, scenarios),
        'gnn': per_scenario_metrics(y_test, gnn_ab_probs, scenarios),  # aynı GNN
    }
    print("  [B] Metrikler hesaplandı ✓")

    # ──────────────────────────────────────────────────────────
    #  KONFİGÜRASYON C — Temiz Karşılaştırma (XGB:13 / GNN:13)
    #  GNN yeniden eğitilir — 13-feature ile farklı mimari
    # ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  KONFİGÜRASYON C — Temiz Karşılaştırma (XGB:13 / GNN:13)")
    print("=" * 60)

    # 13-feature graf (edge_attr=13d, GATv2 attention da 13d görür)
    print("  Graf oluşturuluyor (13-feat)...")
    graph_13 = build_graph(
        df, scaled_clean, node_feats,
        train_mask, val_mask, test_mask,
        num_customers, fraud_scenarios,
    )

    # GNN C: 13-feature, yeni model
    # SentinelV3(edge_feat_dim=13) → GATv2.edge_dim=13, MLP giriş=128+128+13=269
    model_c      = train_gnn(graph_13, edge_feat_dim=len(FEATURES_CLEAN), label='C')
    gnn_c_probs  = infer_gnn(model_c, graph_13)

    all_results['C'] = {
        'xgb': per_scenario_metrics(y_test, xgb_bc_probs, scenarios),  # aynı XGB B ile
        'gnn': per_scenario_metrics(y_test, gnn_c_probs, scenarios),
    }
    print("  [C] Metrikler hesaplandı ✓")

    # ── Temizlik ──
    del df, scaled_full, scaled_clean, graph_16, graph_13
    gc.collect()

    # ── Sonuç tablosu ──
    print_ablation_table(all_results)

    elapsed = time.time() - t_total
    print(f"\n  Toplam süre: {elapsed/60:.1f} dakika\n")


if __name__ == '__main__':
    main()
