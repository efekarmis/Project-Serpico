# [ARŞİV] Bu dosya SentinelV2 döneminden kalmadır.
# Sebep: Production modeli SentinelV3 (SAGE + GATv2) olarak belirlendi.
# train_golden_test.py tüm eğitim pipeline'ını V3 mimarisiyle içermektedir.
# Bu dosya artık aktif olarak çağrılmayan, yalnızca referans amaçlı arşiv niteliğindedir.
# Arşive taşınma tarihi: 2026-04-09
"""
Sentinel V2 — Tam Eğitim Pipeline'ı
=====================================
Bu dosya, 02 notebook'undaki tüm adımların V2 (iyileştirilmiş)
versiyonunu gösterir. Notebook'taki hücrelere sırasıyla kopyalanabilir.

DEĞİŞİKLİK ÖZETİ (V1 → V2):
    ──────────────────────────────────────────────────────────
    Bileşen          │  V1                    │  V2
    ──────────────────────────────────────────────────────────
    Edge features     │  2 (tutar, zaman)      │  9 (+ z-score, saat, frekanslar)
    Node features     │  Yok (Embedding)       │  5 (avg, std, count, partners, type)
    GNN katmanları    │  2 × SAGEConv          │  3 × SAGEConv + BatchNorm
    Sınıflandırıcı    │  1 × Linear            │  2 × MLP (Linear→ReLU→Drop→Linear)
    Loss fonksiyonu   │  Weighted CE           │  Focal Loss (γ=2)
    Optimizer         │  Adam (lr=0.0001)      │  Adam (lr=0.001) + ReduceLROnPlateau
    Hidden channels   │  64                    │  128
    Batch size        │  128                   │  1024
    Komşu örnekleme   │  [5, 5]               │  [15, 10, 5]
    Early stopping    │  Yok                   │  patience=15
    Scaler            │  Tüm veriye fit        │  Sadece train'e fit
    ──────────────────────────────────────────────────────────
"""

# ═══════════════════════════════════════════════════════════════
#  HÜCRE 1: Import ve Ayarlar
# ═══════════════════════════════════════════════════════════════

import os, sys, gc, copy
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

# src/ modülünü import edebilmek için path'e ekle
sys.path.insert(0, os.path.abspath('../src'))
from sentinel import (
    engineer_edge_features,
    scale_features_train_only,
    compute_node_features,
    SentinelV2,
    FocalLoss,
    ENGINEERED_FEATURES,
)

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Cihaz: {device}")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 2: Veri Yükleme
# ═══════════════════════════════════════════════════════════════

RAW_DATA_DIR = '../data/raw/'
all_files = sorted([f for f in os.listdir(RAW_DATA_DIR) if f.endswith('.pkl')])

list_of_dataframes = []
print(f"{len(all_files)} günlük veri dosyası okunuyor...")
for file in all_files:
    df_daily = pd.read_pickle(os.path.join(RAW_DATA_DIR, file))
    list_of_dataframes.append(df_daily)

transactions_df = pd.concat(list_of_dataframes, ignore_index=True)
del list_of_dataframes
gc.collect()
print(f"Toplam işlem sayısı: {len(transactions_df):,}")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 3: Edge Feature Engineering
# ═══════════════════════════════════════════════════════════════

transactions_df = engineer_edge_features(transactions_df)


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 4: Zaman Bazlı Train / Val / Test Ayrımı
# ═══════════════════════════════════════════════════════════════

transactions_df['TX_TIME_DAYS'] = transactions_df['TX_TIME_DAYS'].astype(int)
num_days = transactions_df['TX_TIME_DAYS'].max() + 1

train_end_day = int(num_days * 0.70)
val_end_day   = int(num_days * 0.85)

train_mask = (transactions_df['TX_TIME_DAYS'] <= train_end_day).values
val_mask   = ((transactions_df['TX_TIME_DAYS'] > train_end_day) &
              (transactions_df['TX_TIME_DAYS'] <= val_end_day)).values
test_mask  = (transactions_df['TX_TIME_DAYS'] > val_end_day).values

print(f"Train: {train_mask.sum():,} | Val: {val_mask.sum():,} | Test: {test_mask.sum():,}")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 5: Edge Scaler (Train-Only Fit)
# ═══════════════════════════════════════════════════════════════

scaled_edge_features, edge_scaler = scale_features_train_only(
    transactions_df, train_mask, ENGINEERED_FEATURES
)


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 6: Node Features (Train-Only Hesaplama)
# ═══════════════════════════════════════════════════════════════

num_customers = transactions_df['CUSTOMER_ID'].nunique()
num_terminals = transactions_df['TERMINAL_ID'].nunique()
num_nodes     = num_customers + num_terminals

node_features = compute_node_features(
    transactions_df, train_mask, num_customers, num_terminals
)
print(f"Node features shape: {list(node_features.shape)}")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 7: Graf Verisi Oluşturma
# ═══════════════════════════════════════════════════════════════

# Kenar indeksleri
source_nodes = torch.tensor(
    transactions_df['CUSTOMER_ID'].values, dtype=torch.long
)
target_nodes = torch.tensor(
    transactions_df['TERMINAL_ID'].values + num_customers, dtype=torch.long
)
edge_index = torch.stack([source_nodes, target_nodes], dim=0)

# Kenar özellikleri ve etiketler
edge_attr = torch.tensor(scaled_edge_features, dtype=torch.float)
y = torch.tensor(transactions_df['TX_FRAUD'].values, dtype=torch.long)

# graph_data oluştur
graph_data = Data(
    x          = node_features,    # [14990, 5]  ← YENİ
    edge_index = edge_index,       # [2, 1754155]
    edge_attr  = edge_attr,        # [1754155, 9] ← GENİŞLETİLDİ
    y          = y,                # [1754155]
    num_nodes  = num_nodes,
)

# Maskeleri ekle
graph_data.train_mask = torch.tensor(train_mask)
graph_data.val_mask   = torch.tensor(val_mask)
graph_data.test_mask  = torch.tensor(test_mask)

# Bellek temizliği
del source_nodes, target_nodes, edge_attr, scaled_edge_features, transactions_df
gc.collect()

print(f"\n{'='*55}")
print(f"  Graf Verisi Özeti (Sentinel V2)")
print(f"{'='*55}")
print(f"  {graph_data}")
print(f"{'='*55}")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 8: DataLoader Oluşturma
# ═══════════════════════════════════════════════════════════════
# LinkNeighborLoader için edge_label'a hem etiketi hem edge
# özelliklerini paketliyoruz (mevcut API kısıtlaması).

def create_packed_label(graph_data, mask):
    """Fraud etiketini edge özellikleriyle tek tensörde paketler."""
    labels = graph_data.y[mask].unsqueeze(1).float()   # [N, 1]
    features = graph_data.edge_attr[mask]               # [N, 9]
    return torch.cat([labels, features], dim=1)         # [N, 10]

train_loader = LinkNeighborLoader(
    data=graph_data,
    num_neighbors=[15, 10, 5],  # 3 katman için 3-hop örnekleme
    edge_label_index=graph_data.edge_index[:, graph_data.train_mask],
    edge_label=create_packed_label(graph_data, graph_data.train_mask),
    batch_size=1024,
    shuffle=True,
    num_workers=0,
)

val_loader = LinkNeighborLoader(
    data=graph_data,
    num_neighbors=[15, 10, 5],
    edge_label_index=graph_data.edge_index[:, graph_data.val_mask],
    edge_label=create_packed_label(graph_data, graph_data.val_mask),
    batch_size=1024,
    shuffle=False,
    num_workers=0,
)

test_loader = LinkNeighborLoader(
    data=graph_data,
    num_neighbors=[15, 10, 5],
    edge_label_index=graph_data.edge_index[:, graph_data.test_mask],
    edge_label=create_packed_label(graph_data, graph_data.test_mask),
    batch_size=1024,
    shuffle=False,
    num_workers=0,
)

print(f"DataLoader'lar oluşturuldu:")
print(f"  Train batches: ~{len(train_loader)}")
print(f"  Val   batches: ~{len(val_loader)}")
print(f"  Test  batches: ~{len(test_loader)}")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 9: Model, Loss, Optimizer Tanımlama
# ═══════════════════════════════════════════════════════════════

# Model
model = SentinelV2(
    node_feat_dim=5,
    hidden_channels=128,
    edge_feat_dim=len(ENGINEERED_FEATURES),  # 9
    out_channels=2,
    dropout_rate=0.3,
).to(device)

graph_data = graph_data.to(device)
print(model)

# Focal Loss (sınıf ağırlıklı)
y_labels = graph_data.y
num_normal = (y_labels == 0).sum().item()
num_fraud  = (y_labels == 1).sum().item()
alpha = torch.tensor([1.0, num_normal / num_fraud], dtype=torch.float).to(device)
criterion = FocalLoss(alpha=alpha, gamma=2.0)
print(f"\n{criterion}")
print(f"  Fraud oranı: {num_fraud / len(y_labels) * 100:.2f}%")
print(f"  Alpha[fraud]: {alpha[1]:.1f}x")

# Optimizer + LR Scheduler
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=5
)


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 10: Eğitim ve Test Fonksiyonları
# ═══════════════════════════════════════════════════════════════

def train_epoch():
    """Tek bir eğitim epoch'u."""
    model.train()
    total_loss = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Paketlenmiş veriyi aç
        actual_labels = batch.edge_label[:, 0].long()
        edge_features = batch.edge_label[:, 1:].float()

        # Forward pass — batch.x artık node features içeriyor
        out = model(
            batch.x,
            batch.edge_index,
            batch.edge_label_index,
            edge_features,
        )

        loss = criterion(out, actual_labels)
        loss.backward()

        # Gradient clipping — eğitim kararlılığı için
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(train_loader)


@torch.no_grad()
def evaluate(loader):
    """Validasyon veya test seti değerlendirmesi."""
    model.eval()
    all_probs, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)

        actual_labels = batch.edge_label[:, 0].long()
        edge_features = batch.edge_label[:, 1:].float()

        out = model(
            batch.x,
            batch.edge_index,
            batch.edge_label_index,
            edge_features,
        )

        probs = F.softmax(out, dim=-1)
        all_probs.append(probs.cpu())
        all_labels.append(actual_labels.cpu())

    all_probs  = torch.cat(all_probs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    auprc = average_precision_score(all_labels.numpy(), all_probs[:, 1].numpy())
    auroc = roc_auc_score(all_labels.numpy(), all_probs[:, 1].numpy())

    return auprc, auroc


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 11: Eğitim Döngüsü (Early Stopping + Best Model)
# ═══════════════════════════════════════════════════════════════

NUM_EPOCHS = 100
EARLY_STOP_PATIENCE = 15

best_val_auprc = 0
best_model_wts = copy.deepcopy(model.state_dict())
epochs_no_improve = 0

# Eğitim geçmişi (grafik için)
history = {
    'epoch': [], 'loss': [],
    'val_auprc': [], 'val_auroc': [],
}

print(f"\n{'='*60}")
print(f"  Sentinel V2 — Eğitim Başlıyor")
print(f"  Epochs: {NUM_EPOCHS} | Early Stop: {EARLY_STOP_PATIENCE}")
print(f"  LR: {optimizer.param_groups[0]['lr']} | Batch: 1024")
print(f"{'='*60}\n")

for epoch in range(1, NUM_EPOCHS + 1):
    loss = train_epoch()
    val_auprc, val_auroc = evaluate(val_loader)

    # LR scheduler güncelle
    scheduler.step(val_auprc)

    # Geçmişi kaydet
    history['epoch'].append(epoch)
    history['loss'].append(loss)
    history['val_auprc'].append(val_auprc)
    history['val_auroc'].append(val_auroc)

    # En iyi model kontrolü
    if val_auprc > best_val_auprc:
        best_val_auprc = val_auprc
        best_model_wts = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
        print(f"Epoch {epoch:03d} ★ YENİ REKOR! "
              f"Loss: {loss:.4f} | Val AUPRC: {val_auprc:.4f} | AUROC: {val_auroc:.4f}")
    else:
        epochs_no_improve += 1
        if epoch % 5 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:03d}   "
                  f"Loss: {loss:.4f} | Val AUPRC: {val_auprc:.4f} | "
                  f"LR: {lr:.6f} | No improve: {epochs_no_improve}")

    # Early stopping
    if epochs_no_improve >= EARLY_STOP_PATIENCE:
        print(f"\n⛔ Early stopping @ epoch {epoch} "
              f"({EARLY_STOP_PATIENCE} epoch boyunca iyileşme yok)")
        break

print(f"\n{'='*60}")
print(f"  Eğitim tamamlandı — En iyi Val AUPRC: {best_val_auprc:.4f}")
print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 12: Test Değerlendirmesi
# ═══════════════════════════════════════════════════════════════

# En iyi modeli yükle
model.load_state_dict(best_model_wts)
test_auprc, test_auroc = evaluate(test_loader)

print(f"\n{'='*60}")
print(f"  ★ TEST SONUÇLARI (Sentinel V2)")
print(f"{'='*60}")
print(f"  Test AUPRC  : {test_auprc:.4f}   (V1 baseline: 0.2109)")
print(f"  Test AUROC  : {test_auroc:.4f}   (V1 baseline: 0.6475)")
print(f"{'='*60}")

# İyileşme hesapla
auprc_improvement = ((test_auprc - 0.2109) / 0.2109) * 100
auroc_improvement = ((test_auroc - 0.6475) / 0.6475) * 100
print(f"  AUPRC iyileşme: {auprc_improvement:+.1f}%")
print(f"  AUROC iyileşme: {auroc_improvement:+.1f}%")


# ═══════════════════════════════════════════════════════════════
#  HÜCRE 13: Eğitim Eğrisi Grafiği
# ═══════════════════════════════════════════════════════════════

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss eğrisi
ax1.plot(history['epoch'], history['loss'], 'r-o', markersize=3, label='Train Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Sentinel V2: Eğitim Kaybı')
ax1.legend()
ax1.grid(True, alpha=0.3)

# AUPRC eğrisi
ax2.plot(history['epoch'], history['val_auprc'], 'b-s', markersize=3, label='Val AUPRC')
ax2.plot(history['epoch'], history['val_auroc'], 'g-^', markersize=3, label='Val AUROC')
ax2.axhline(y=0.2109, color='r', linestyle='--', alpha=0.5, label='V1 AUPRC (0.2109)')
ax2.axhline(y=0.6475, color='orange', linestyle='--', alpha=0.5, label='V1 AUROC (0.6475)')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Skor')
ax2.set_title('Sentinel V2: Doğrulama Performansı')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../sentinel_v2_training_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("Grafik kaydedildi: sentinel_v2_training_curve.png")
