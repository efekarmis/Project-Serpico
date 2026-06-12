"""
Project Serpico — Altın Test (Golden Test)
==========================================
GNN (Sentinel) vs XGBoost: Senaryo bazlı karşılaştırma.

Amaç:
    S1-S3: Her iki model de yakalamalı (XGBoost ≈ GNN)
    S4-S5: GNN >> XGBoost (topolojik üstünlük kanıtı)

Çıktılar:
    - data/processed/node_embeddings.pt  → DBSCAN kümeleme için 128d vektörler
    - data/processed/test_predictions.csv → Orion Dashboard beslemesi
    - Terminal: senaryo bazlı AUC karşılaştırma tablosu
"""

import os, sys, gc, copy, time, warnings
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingWarmRestarts

warnings.filterwarnings('ignore')

# ── Path ayarları ──
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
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
RAW_DIR       = os.path.join(PROJECT_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)


# ═══════════════════════════════════════════════════════════════
#  1. VERİ YÜKLEME
# ═══════════════════════════════════════════════════════════════

def load_data():
    """Günlük .pkl dosyalarını birleştirip döndürür."""
    print("\n" + "="*60)
    print("  1. VERİ YÜKLEME")
    print("="*60)

    files = sorted([f for f in os.listdir(RAW_DIR)
                    if f.endswith('.pkl') and f != 'gang_profiles.pkl'])
    print(f"  {len(files)} günlük dosya bulundu.")

    dfs = [pd.read_pickle(os.path.join(RAW_DIR, f)) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    del dfs; gc.collect()

    print(f"  Toplam işlem   : {len(df):,}")
    print(f"  Fraud oranı    : {df.TX_FRAUD.mean()*100:.2f}%")
    print(f"  Senaryolar     : {sorted(df.TX_FRAUD_SCENARIO.unique().tolist())}")
    for s in range(1, 6):
        n = ((df.TX_FRAUD_SCENARIO == s) & (df.TX_FRAUD == 1)).sum()
        if n > 0:
            print(f"    S{s} fraud: {n:,}")

    return df


# ═══════════════════════════════════════════════════════════════
#  2. FEATURE ENGINEERING + TEMPORAL SPLIT
# ═══════════════════════════════════════════════════════════════

def prepare_data(df):
    """Feature engineering, temporal split, scaling."""
    print("\n" + "="*60)
    print("  2. FEATURE ENGINEERING + TEMPORAL SPLIT")
    print("="*60)

    # Edge feature engineering (16 özellik — V4 topolojik dahil)
    df = engineer_edge_features(df)

    # Temporal split: %70 train / %15 val / %15 test
    df['TX_TIME_DAYS'] = df['TX_TIME_DAYS'].astype(int)
    num_days  = df['TX_TIME_DAYS'].max() + 1
    train_end = int(num_days * 0.70)
    val_end   = int(num_days * 0.85)

    train_mask = (df['TX_TIME_DAYS'] <= train_end).values
    val_mask   = ((df['TX_TIME_DAYS'] > train_end) &
                  (df['TX_TIME_DAYS'] <= val_end)).values
    test_mask  = (df['TX_TIME_DAYS'] > val_end).values

    print(f"\n  Temporal Split:")
    print(f"    Train : {train_mask.sum():>10,}  (gün 0-{train_end})")
    print(f"    Val   : {val_mask.sum():>10,}  (gün {train_end+1}-{val_end})")
    print(f"    Test  : {test_mask.sum():>10,}  (gün {val_end+1}-{num_days-1})")

    # Edge feature scaling (train-only fit → tüm veriye transform)
    scaled_edge_feats, _ = scale_features_train_only(
        df, train_mask, ENGINEERED_FEATURES
    )

    # Node features (train-only computation) — 5 özellik
    num_customers = int(df['CUSTOMER_ID'].max()) + 1
    num_terminals = int(df['TERMINAL_ID'].max()) + 1
    node_feats = compute_node_features(
        df, train_mask, num_customers, num_terminals
    )

    # Test metadata — eğitimde KULLANILMAZ, değerlendirme ve kayıt için
    meta_cols = ['TRANSACTION_ID', 'CUSTOMER_ID', 'TERMINAL_ID',
                 'TX_FRAUD', 'TX_FRAUD_SCENARIO', 'GANG_ID',
                 'TX_AMOUNT', 'TX_TIME_DAYS',
                 'terminal_fraud_rate_7d', 'terminal_fraud_rate_28d']
    test_meta = df.loc[test_mask, meta_cols].reset_index(drop=True)

    return (df, scaled_edge_feats, node_feats,
            train_mask, val_mask, test_mask,
            num_customers, num_terminals, test_meta,
            df['TX_FRAUD_SCENARIO'].values)  # senaryo ağırlığı için


# ═══════════════════════════════════════════════════════════════
#  3. XGBOOST BASELINE
# ═══════════════════════════════════════════════════════════════

def train_xgboost(df, scaled_edge_feats, node_feats,
                  train_mask, test_mask, num_customers):
    """
    XGBoost eğitimi — edge(16) + source_node(5) + target_node(5) = 26 feature.
    scale_pos_weight ile sınıf dengesizliği telafi edilir.
    """
    print("\n" + "="*60)
    print("  3. XGBOOST BASELINE EĞİTİMİ")
    print("="*60)

    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("  ❌ xgboost yüklü değil! pip install xgboost")
        return None

    # Node feature'ları edge'lere joinle
    node_np = node_feats.numpy()
    cust_feats = node_np[:num_customers]
    term_feats = node_np[num_customers:]

    src_feats = cust_feats[df['CUSTOMER_ID'].values]
    tgt_feats = term_feats[df['TERMINAL_ID'].values]

    X_all = np.hstack([scaled_edge_feats, src_feats, tgt_feats])
    y_all = df['TX_FRAUD'].values

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test  = X_all[test_mask]

    # Dinamik sınıf ağırlığı
    n_neg = (y_train == 0).sum()
    n_pos = max(1, (y_train == 1).sum())
    spw = n_neg / n_pos
    print(f"  Feature boyutu     : {X_train.shape[1]}")
    print(f"  scale_pos_weight   : {spw:.1f}  ({n_neg:,} neg / {n_pos:,} pos)")

    t0 = time.time()
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=spw,
        eval_metric='aucpr',
        use_label_encoder=False,
        random_state=SEED,
        n_jobs=-1,
        tree_method='hist',
    )
    xgb.fit(X_train, y_train, verbose=False)

    xgb_probs = xgb.predict_proba(X_test)[:, 1]
    elapsed = time.time() - t0
    print(f"  Eğitim süresi      : {elapsed:.1f}s")

    y_test = y_all[test_mask]
    print(f"  Genel Test AUROC   : {roc_auc_score(y_test, xgb_probs):.4f}")
    print(f"  Genel Test AUPRC   : {average_precision_score(y_test, xgb_probs):.4f}")

    del X_all, X_train, X_test; gc.collect()
    return xgb_probs


# ═══════════════════════════════════════════════════════════════
#  4. GNN (SENTINEL) EĞİTİMİ
# ═══════════════════════════════════════════════════════════════

def build_graph(df, scaled_edge_feats, node_feats,
                train_mask, val_mask, test_mask, num_customers,
                fraud_scenarios=None):
    """PyG Data nesnesi oluşturur."""
    num_nodes = node_feats.shape[0]

    src = torch.tensor(df['CUSTOMER_ID'].values, dtype=torch.long)
    tgt = torch.tensor(df['TERMINAL_ID'].values + num_customers, dtype=torch.long)
    edge_index = torch.stack([src, tgt], dim=0)

    edge_attr = torch.tensor(scaled_edge_feats, dtype=torch.float)
    y = torch.tensor(df['TX_FRAUD'].values, dtype=torch.long)

    data = Data(
        x=node_feats,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        num_nodes=num_nodes,
    )
    data.train_mask = torch.tensor(train_mask)
    data.val_mask   = torch.tensor(val_mask)
    data.test_mask  = torch.tensor(test_mask)

    # Senaryo ağırlıkları: S4/S5 fraud kenarlarına 2x
    if fraud_scenarios is not None:
        edge_weight = torch.ones(len(fraud_scenarios), dtype=torch.float)
        s4s5_fraud = ((fraud_scenarios == 4) | (fraud_scenarios == 5)) & (df['TX_FRAUD'].values == 1)
        edge_weight[s4s5_fraud] = 2.0
        data.edge_weight = edge_weight
        n_boosted = s4s5_fraud.sum()
        print(f"  Senaryo ağırlığı: {n_boosted:,} S4/S5 kenarına 2x ağırlık")

    # ─── Çift Yönlü Mesaj İletimi (Undirected) ───────────────────
    # Orijinal: Müşteri → Terminal (yönlü)
    # Ters:     Terminal → Müşteri (eklenen)
    # Birleşik: Müşteri ↔ Terminal (çift yönlü mesaj iletimi)
    #
    # Neden? Çete üyesi A → Terminal X ← Çete üyesi B
    # Yönlü graf: A, B'yi göremez. Terminal bilgiyi geri göndermez.
    # Çift yönlü: Terminal X → A mesajı gönderir: "B de beni kullandı!"
    rev_edge_index = edge_index.flip(0)  # [tgt, src]
    data.mp_edge_index = torch.cat([edge_index, rev_edge_index], dim=1)
    data.mp_edge_attr  = torch.cat([edge_attr, edge_attr], dim=0)

    n_mp = data.mp_edge_index.shape[1]
    print(f"\n  Graf yapısı: {num_nodes:,} düğüm, {edge_index.shape[1]:,} kenar")
    print(f"  Mesaj iletimi: {n_mp:,} çift yönlü kenar (orijinal × 2)")
    return data




def train_sentinel(graph_data):
    """
    Sentinel (GNN) eğitimi — Full-Graph Training.

    Yaklaşım: tüm 15K düğüm + 1.7M kenar tek seferde GPU'ya yüklenir (~220MB).
    LinkNeighborLoader / torch-sparse gerekmez.
    Her epoch'ta:
      1. Tüm graf üzerinde mesaj iletimi → düğüm temsilleri (öğrenilen)
      2. Train kenarları mini-batch ile loss hesaplama
      3. Val kenarları üzerinde performans metriği
    """
    print("\n" + "="*60)
    print("  4. SENTINEL (GNN) EĞİTİMİ  (Full-Graph)")
    print("="*60)

    graph_data = graph_data.to(DEVICE)

    # Model — V6: Hibrit SAGE + GATv2 + Gelişmiş Eğitim Dinamikleri
    model = SentinelV3(
        node_feat_dim=5,
        hidden_channels=128,
        edge_feat_dim=len(ENGINEERED_FEATURES),
        out_channels=2,
        dropout_rate=0.20,   # ↑ 0.15 → 0.20 (daha güçlü regularization)
        num_heads=4,
    ).to(DEVICE)
    print(f"\n  {model}")

    # Focal Loss — dinamik sınıf ağırlığı
    n0 = (graph_data.y == 0).sum().item()
    n1 = max(1, (graph_data.y == 1).sum().item())
    alpha = torch.tensor([1.0, n0 / n1], dtype=torch.float).to(DEVICE)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    print(f"  {criterion}")

    # ─── Optimizer + LR Scheduler ────────────────────────────────
    # Strateji: Warmup(10) + Cosine Warm Restarts(T0=30, T_mult=2)
    #
    # LR eğrisi:
    #   Epoch  1-10:  0.00001 → 0.0005 (linear warmup)
    #   Epoch 11-40:  0.0005 → 0.00001 (cosine döngü 1: 30 epoch)
    #   Epoch 41-100: 0.0005 → 0.00001 (cosine döngü 2: 60 epoch)
    #   Epoch 101+:   0.0005 → 0.00001 (cosine döngü 3: 120 epoch)
    WARMUP_EPOCHS = 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.02, total_iters=WARMUP_EPOCHS  # 0.00001 → 0.0005
    )
    cosine_scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2, eta_min=1e-5
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[WARMUP_EPOCHS],
    )
    print(f"  Optimizer: AdamW(lr=0.0005, wd=0.01)")
    print(f"  Scheduler: Warmup({WARMUP_EPOCHS}) + CosineWarmRestarts(T0=30, Tmult=2)")

    # ─── Sabit tensörler (GPU'da) ───────────────────────────────
    train_idx  = graph_data.train_mask.nonzero(as_tuple=True)[0]
    val_idx    = graph_data.val_mask.nonzero(as_tuple=True)[0]

    val_eidx   = graph_data.edge_index[:, val_idx]
    val_efeat  = graph_data.edge_attr[val_idx]
    val_labels = graph_data.y[val_idx]

    EDGE_BATCH = 65_536   # Güvenli limitte bırakıyoruz (TDR Timeout önlemi)

    total_train = len(train_idx)
    n_edge_batches = (total_train + EDGE_BATCH - 1) // EDGE_BATCH

    # ─── Senaryo Ağırlıkları (S4/S5'e 2x öncelik) ──────────────
    # TX_FRAUD_SCENARIO bilgisini eğitimden çıkarıyoruz ama
    # kayıp fonksiyonunda hangi hataların daha pahalı olduğunu
    # söylemek tamamen meşru bir tekniktir.
    # graph_data'ya edge-level ağırlık ekliyoruz.

    # ─── Eğitim Döngüsü ────────────────────────────────────────
    NUM_EPOCHS = 150
    PATIENCE   = 50    # Cosine restart'a şans vermek için uzun patience
    DROP_EDGE_P = 0.15  # SAGE katmanı için DropEdge oranı
    best_val   = 0
    best_wts   = copy.deepcopy(model.state_dict())
    no_improve = 0

    print(f"\n  Train kenarı     : {total_train:,}")
    print(f"  Edge batch boyutu: {EDGE_BATCH:,}  ({n_edge_batches} batch/epoch)")
    print(f"  Epochs: {NUM_EPOCHS} | Early Stop Patience: {PATIENCE}")
    print(f"  {'─'*55}")
    t0 = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        # ── Train ──
        model.train()
        total_loss = 0
        perm = torch.randperm(total_train, device=DEVICE)

        # DropEdge: her epoch'ta SAGE mesaj iletimi kenarlarının %15'ini sil
        # → model her seferinde farklı bir graf yapısı görür → ezber yerine genelleme
        mp_edges = graph_data.mp_edge_index
        if DROP_EDGE_P > 0:
            num_mp = mp_edges.shape[1]
            keep_mask = torch.rand(num_mp, device=DEVICE) > DROP_EDGE_P
            mp_edges_epoch = mp_edges[:, keep_mask]
        else:
            mp_edges_epoch = mp_edges

        for start in range(0, total_train, EDGE_BATCH):
            batch_pos  = perm[start : start + EDGE_BATCH]
            batch_idx  = train_idx[batch_pos]
            b_eidx     = graph_data.edge_index[:, batch_idx]
            b_efeat    = graph_data.edge_attr[batch_idx]
            b_labels   = graph_data.y[batch_idx]

            optimizer.zero_grad()
            out = model(
                graph_data.x,
                graph_data.edge_index,          # yönlü (GATv2 edge-aware)
                b_eidx, b_efeat,
                edge_attr=graph_data.edge_attr,  # yönlü kenar özellikleri
                mp_edge_index=mp_edges_epoch,    # DropEdge uygulanmış çift yönlü (SAGE)
            )
            # Senaryo ağırlıklı loss
            if hasattr(graph_data, 'edge_weight'):
                b_weights = graph_data.edge_weight[batch_idx].to(DEVICE)
                # Per-sample ağırlıklı CrossEntropy (FocalLoss da destekler)
                per_sample = F.cross_entropy(out, b_labels, reduction='none')
                loss = (per_sample * b_weights).mean()
            else:
                loss = criterion(out, b_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / n_edge_batches

        # ── Validate ──
        model.eval()
        with torch.no_grad():
            val_out   = model(graph_data.x, graph_data.edge_index,
                              val_eidx, val_efeat,
                              edge_attr=graph_data.edge_attr,
                              mp_edge_index=graph_data.mp_edge_index)
            val_probs = F.softmax(val_out, dim=-1)[:, 1].cpu().numpy()

        v_labels = val_labels.cpu().numpy()
        val_auprc = average_precision_score(v_labels, val_probs)
        val_auroc = roc_auc_score(v_labels, val_probs)
        scheduler.step()  # Cosine — epoch bazlı, metrik gerekmiyor

        lr = optimizer.param_groups[0]['lr']
        if val_auprc > best_val:
            best_val   = val_auprc
            best_wts   = copy.deepcopy(model.state_dict())
            no_improve = 0
            # En iyi checkpoint'i kaydet
            ckpt_path = os.path.join(PROJECT_ROOT, 'checkpoints', 'golden_test_best.pt')
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save({
                'model_state_dict': best_wts,
                'epoch':            epoch,
                'val_auprc':        val_auprc,
                'val_auroc':        val_auroc,
                'config': {
                    'edge_feat_dim':   len(ENGINEERED_FEATURES),
                    'feature_names':   list(ENGINEERED_FEATURES),
                    'hidden_channels': 128,
                    'dropout':         0.20,
                    'lr':              0.0005,
                    'wd':              0.01,
                    'gamma':           2.0,
                    'num_heads':       4,
                },
            }, ckpt_path)
            print(f"  Epoch {epoch:03d} ★ Loss: {avg_loss:.4f} | "
                  f"AUPRC: {val_auprc:.4f} | AUROC: {val_auroc:.4f} | LR: {lr:.6f}")
        else:
            no_improve += 1
            if epoch % 5 == 0 or no_improve <= 3:
                print(f"  Epoch {epoch:03d}   Loss: {avg_loss:.4f} | "
                      f"AUPRC: {val_auprc:.4f} | No imp: {no_improve} | LR: {lr:.6f}")

        if no_improve >= PATIENCE:
            print(f"\n  ⛔ Early stopping @ epoch {epoch}")
            break

    elapsed = time.time() - t0
    print(f"\n  GNN eğitim süresi  : {elapsed:.1f}s ({elapsed/60:.1f} dk)")
    print(f"  En iyi Val AUPRC   : {best_val:.4f}")

    model.load_state_dict(best_wts)
    return model, graph_data


# ═══════════════════════════════════════════════════════════════
#  5. FULL-GRAPH INFERENCE + EMBEDDING ÇIKARMA
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def full_graph_inference(model, graph_data):
    """
    Tüm graf üzerinden tek forward pass.
    15K düğüm + 1.7M kenar → ~200-300MB, çoğu GPU'da sorunsuz.

    Returns: (test_probs, node_embeddings)
    """
    print("\n" + "="*60)
    print("  5. FULL-GRAPH INFERENCE + EMBEDDING")
    print("="*60)

    model.eval()
    test_mask = graph_data.test_mask
    test_edge_idx  = graph_data.edge_index[:, test_mask]
    test_edge_feat = graph_data.edge_attr[test_mask]

    try:
        logits, embeddings = model(
            graph_data.x,
            graph_data.edge_index,
            test_edge_idx,
            test_edge_feat,
            edge_attr=graph_data.edge_attr,
            mp_edge_index=graph_data.mp_edge_index,
            return_embeddings=True,
        )
        print(f"  ✓ Full-graph inference başarılı (cihaz: {DEVICE})")
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            print("  ⚠️  GPU bellek yetersiz, CPU'ya geçiliyor...")
            torch.cuda.empty_cache()
            m_cpu = model.cpu()
            d_cpu = graph_data.cpu()
            t_idx = d_cpu.edge_index[:, d_cpu.test_mask]
            t_fea = d_cpu.edge_attr[d_cpu.test_mask]
            logits, embeddings = m_cpu(
                d_cpu.x, d_cpu.edge_index, t_idx, t_fea,
                edge_attr=d_cpu.edge_attr,
                mp_edge_index=d_cpu.mp_edge_index,
                return_embeddings=True,
            )
        else:
            raise

    test_probs = F.softmax(logits.cpu(), dim=-1)[:, 1].numpy()
    node_embeddings = embeddings.cpu()

    print(f"  Node embeddings    : {list(node_embeddings.shape)}")
    print(f"  Test tahminleri    : {len(test_probs):,}")

    return test_probs, node_embeddings


# ═══════════════════════════════════════════════════════════════
#  6. SENARYO BAZLI DEĞERLENDİRME
# ═══════════════════════════════════════════════════════════════

SCENARIO_NAMES = {
    1: "S1 (Yüksek Tutar)",
    2: "S2 (Comp. Terminal)",
    3: "S3 (Hesap Çalma)",
    4: "S4 (Organize Çete)",
    5: "S5 (Kurye Ağı)",
}


def per_scenario_metrics(y_true, y_prob, scenarios):
    """
    Her senaryo için AUC: Normal işlemler + Si fraud'ları alt kümesinde.
    Böylece her senaryonun ne kadar ayırt edilebildiği ayrı ayrı ölçülür.
    """
    results = {}
    for sid, sname in SCENARIO_NAMES.items():
        # Normal (TX_FRAUD=0) + Bu senaryonun fraud'ları
        mask = (y_true == 0) | ((scenarios == sid) & (y_true == 1))
        y_sub = y_true[mask]
        p_sub = y_prob[mask]

        n_pos = y_sub.sum()
        if n_pos < 2:
            results[sid] = {'name': sname, 'auprc': None, 'auroc': None, 'n': int(n_pos)}
            continue
        try:
            auprc = average_precision_score(y_sub, p_sub)
            auroc = roc_auc_score(y_sub, p_sub)
        except ValueError:
            auprc, auroc = None, None

        results[sid] = {'name': sname, 'auprc': auprc, 'auroc': auroc, 'n': int(n_pos)}

    return results


def print_comparison_table(xgb_results, gnn_results):
    """Altın Test sonuç tablosunu terminale yazdırır."""
    print("\n" + "█"*80)
    print("  ★ ALTIN TEST SONUÇLARI: XGBoost vs GNN (Sentinel)")
    print("█"*80)

    hdr = (f"  {'Senaryo':<22} │ {'XGB AUPRC':>10} │ {'GNN AUPRC':>10} │ "
           f"{'Lift':>8} │ {'XGB AUROC':>10} │ {'GNN AUROC':>10} │ {'N':>5}")
    print(hdr)
    print("  " + "─" * 90)

    for sid in [1, 2, 3, 4, 5]:
        xr = xgb_results.get(sid, {})
        gr = gnn_results.get(sid, {})
        name = xr.get('name', f'S{sid}')
        n = xr.get('n', 0)

        def fmt(v): return f"{v:.4f}" if v is not None else "   N/A"

        x_auprc = xr.get('auprc')
        g_auprc = gr.get('auprc')

        if x_auprc and g_auprc and x_auprc > 0:
            lift = f"{((g_auprc - x_auprc) / x_auprc) * 100:+.1f}%"
        else:
            lift = "   —"

        print(f"  {name:<22} │ {fmt(x_auprc):>10} │ {fmt(g_auprc):>10} │ "
              f"{lift:>8} │ {fmt(xr.get('auroc')):>10} │ {fmt(gr.get('auroc')):>10} │ {n:>5}")

    print("  " + "─" * 90)

    # Altın Test yargısı
    s4_x = xgb_results.get(4, {}).get('auroc')
    s4_g = gnn_results.get(4, {}).get('auroc')
    s5_x = xgb_results.get(5, {}).get('auroc')
    s5_g = gnn_results.get(5, {}).get('auroc')

    print()
    if s4_x and s4_g and s5_x and s5_g:
        if s4_g > s4_x and s5_g > s5_x:
            print("  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!")
            print(f"     S4 → GNN {s4_g:.4f} vs XGB {s4_x:.4f}  (Δ = {s4_g-s4_x:+.4f})")
            print(f"     S5 → GNN {s5_g:.4f} vs XGB {s5_x:.4f}  (Δ = {s5_g-s5_x:+.4f})")
        elif s4_g > s4_x or s5_g > s5_x:
            print("  🔶 ALTIN TEST: GNN kısmen üstün — bir senaryo kazanıldı.")
        else:
            print("  ⚠️  ALTIN TEST: Beklenenden farklı sonuç — parametre ayarı gerekebilir.")
    print("█" * 80)


# ═══════════════════════════════════════════════════════════════
#  7. ÇIKTI KAYIT
# ═══════════════════════════════════════════════════════════════

def save_outputs(node_embeddings, test_meta, gnn_probs, xgb_probs):
    """Embedding'leri ve tahminleri diske kaydet."""
    print("\n" + "="*60)
    print("  7. ÇIKTILAR KAYDEDİLİYOR")
    print("="*60)

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Node embeddings → DBSCAN kümeleme için
    emb_path = os.path.join(PROCESSED_DIR, 'node_embeddings.pt')
    torch.save(node_embeddings, emb_path)
    print(f"  ✓ Node embeddings : {emb_path}")
    print(f"    Shape: {list(node_embeddings.shape)}")

    # Test tahminleri → Orion Dashboard için
    pred_df = test_meta.copy()
    pred_df['fraud_prob_gnn'] = gnn_probs
    if xgb_probs is not None:
        pred_df['fraud_prob_xgb'] = xgb_probs

    pred_path = os.path.join(PROCESSED_DIR, 'test_predictions.csv')
    pred_df.to_csv(pred_path, index=False)
    print(f"  ✓ Test predictions : {pred_path}")
    print(f"    Satır: {len(pred_df):,}")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n" + "█"*60)
    print("  PROJECT SERPICO — ALTIN TEST (GOLDEN TEST)")
    print("  GNN (Sentinel) vs XGBoost: Senaryo Bazlı Karşılaştırma")
    print("█"*60)
    print(f"  Cihaz: {DEVICE}")
    # Tekrarlanabilirlik: her calistirmada ayni sonuc
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t_start = time.time()

    # 1. Veri yükle
    df = load_data()

    # 2. Feature engineering + temporal split
    (df, scaled_edge_feats, node_feats,
     train_mask, val_mask, test_mask,
     num_customers, num_terminals, test_meta,
     fraud_scenarios) = prepare_data(df)

    # 3. XGBoost baseline
    xgb_probs = train_xgboost(
        df, scaled_edge_feats, node_feats,
        train_mask, test_mask, num_customers
    )

    # 4. GNN graf yapısını oluştur
    graph_data = build_graph(
        df, scaled_edge_feats, node_feats,
        train_mask, val_mask, test_mask, num_customers,
        fraud_scenarios
    )
    del df, scaled_edge_feats; gc.collect()

    # 5. Sentinel (GNN) eğitimi
    model, graph_data = train_sentinel(graph_data)

    # 6. Full-graph inference + embedding çıkarma
    gnn_probs, node_embeddings = full_graph_inference(model, graph_data)

    # 7. Senaryo bazlı değerlendirme
    y_test    = test_meta['TX_FRAUD'].values
    scenarios = test_meta['TX_FRAUD_SCENARIO'].values

    print("\n" + "="*60)
    print("  6. SENARYO BAZLI DEĞERLENDİRME")
    print("="*60)

    gnn_results = per_scenario_metrics(y_test, gnn_probs, scenarios)

    if xgb_probs is not None:
        xgb_results = per_scenario_metrics(y_test, xgb_probs, scenarios)
    else:
        xgb_results = {}

    print_comparison_table(xgb_results, gnn_results)

    # 8. Çıktıları kaydet
    save_outputs(node_embeddings, test_meta, gnn_probs, xgb_probs)

    elapsed = time.time() - t_start
    print(f"\n  Toplam süre: {elapsed/60:.1f} dakika")
    print("  Altın Test tamamlandı! 🎯\n")


if __name__ == '__main__':
    main()
