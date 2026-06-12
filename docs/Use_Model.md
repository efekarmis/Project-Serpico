# Project Serpico — Production Model Konfigürasyonu
## SentinelV3: Hibrit SAGE + GATv2 (Deney 10)

> **Bu doküman, 11 deney sonucunda kesinleşen production-ready model
> konfigürasyonunu tanımlar.** Tüm deneme sürecinin detayları için
> bkz. [Model_Upgrade.md](Model_Upgrade.md)

---

## 1. Mimari: SentinelV3

```
┌─────────────────────────────────────────────────────────┐
│                    SentinelV3                            │
│                                                         │
│  Girdi: 15,000 düğüm × 5 özellik                       │
│         1,754,689 kenar × 16 özellik                    │
│                                                         │
│  ┌─────────────────────────────────────────────┐        │
│  │ Node Projection: 5d → 128d + ReLU + Dropout │        │
│  └──────────────────┬──────────────────────────┘        │
│                     ▼                                   │
│  ┌─────────────────────────────────────────────┐        │
│  │ Katman 1: SAGEConv (128 → 128)              │        │
│  │   • Çift yönlü mesaj iletimi (3.5M kenar)   │        │
│  │   • Mean aggregation                         │        │
│  │   • + BatchNorm + ReLU + Dropout + Residual  │        │
│  └──────────────────┬──────────────────────────┘        │
│                     ▼                                   │
│  ┌─────────────────────────────────────────────┐        │
│  │ Katman 2: GATv2Conv (128 → 32×4 = 128)      │        │
│  │   • Tek yönlü mesaj iletimi (1.7M kenar)    │        │
│  │   • Edge-Aware Attention (edge_dim=16)       │        │
│  │   • 4 attention kafası                       │        │
│  │   • + BatchNorm + ELU + Dropout + Residual   │        │
│  └──────────────────┬──────────────────────────┘        │
│                     ▼                                   │
│  ┌─────────────────────────────────────────────┐        │
│  │ Katman 3: GATv2Conv (128 → 32×4 = 128)      │        │
│  │   • Tek yönlü mesaj iletimi (1.7M kenar)    │        │
│  │   • Edge-Aware Attention (edge_dim=16)       │        │
│  │   • 4 attention kafası                       │        │
│  │   • + BatchNorm + ELU + Dropout + Residual   │        │
│  └──────────────────┬──────────────────────────┘        │
│                     ▼                                   │
│  ┌─────────────────────────────────────────────┐        │
│  │ MLP Classifier:                              │        │
│  │   [src_embed(128) ⊕ tgt_embed(128) ⊕ edge(16)]     │
│  │   → 272d → 128d → 64d → 2d (fraud/legit)   │        │
│  └─────────────────────────────────────────────┘        │
│                                                         │
│  Toplam Parametre: 148,674                              │
└─────────────────────────────────────────────────────────┘
```

### Kaynak Dosyalar
- **Model:** `src/sentinel/model.py` → `SentinelV3` sınıfı
- **Eğitim:** `src/sentinel/train_golden_test.py`
- **Feature Engineering:** `src/sentinel/feature_engineering.py`
- **Node Features:** `src/sentinel/node_features.py`
- **Loss:** `src/sentinel/loss_functions.py` → `FocalLoss`

---

## 2. Hiperparametreler

### Model Parametreleri

```python
model = SentinelV3(
    node_feat_dim=5,
    hidden_channels=128,
    edge_feat_dim=16,         # V4 topolojik featurelar dahil
    out_channels=2,
    dropout_rate=0.20,        # Güçlü regularization
    num_heads=4,              # GATv2 attention kafası
)
```

### Optimizer & Scheduler

```python
optimizer = AdamW(
    model.parameters(),
    lr=0.0005,                # Düşük başlangıç (warmup ile yükselir)
    weight_decay=0.01,        # Güçlü L2 regularization
)

# Faz 1: Linear Warmup (10 epoch) → LR: 0.00001 → 0.0005
# Faz 2: Cosine Warm Restarts (T0=30, T_mult=2) → periyodik yeniden doğuş
scheduler = SequentialLR(
    optimizer,
    schedulers=[
        LinearLR(optimizer, start_factor=0.02, total_iters=10),
        CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-5),
    ],
    milestones=[10],
)
```

### Eğitim Parametreleri

| Parametre | Değer | Açıklama |
|-----------|:-----:|----------|
| EPOCHS | 150 | Cosine 3 döngü için yeterli |
| PATIENCE | 50 | Her restart'a şans ver |
| EDGE_BATCH | 65,536 | GPU güvenliği (TDR önlemi) |
| DROP_EDGE_P | 0.15 | SAGE kenarlarının %15'i her epoch silinir |

### Loss Fonksiyonu

```python
# Dinamik sınıf ağırlığı
alpha = [1.0, n_negative / n_positive]  # ≈ [1.0, 104.4]
criterion = FocalLoss(alpha=alpha, gamma=2.0)

# S4/S5 fraud kenarlarına 2x ağırlık (build_graph'ta)
edge_weight[s4s5_fraud_mask] = 2.0
```

---

## 3. Feature Engineering (16 Özellik)

### Kenar Özellikleri (Edge Features)

| # | Feature | Kaynak | Açıklama |
|:-:|---------|--------|----------|
| 1 | `hour_sin` | TX_TIME_SECONDS | Dairesel saat (sin) |
| 2 | `hour_cos` | TX_TIME_SECONDS | Dairesel saat (cos) |
| 3 | `amount_zscore` | TX_AMOUNT | Z-score normalize tutar |
| 4 | `customer_tx_freq_1d` | CUSTOMER_ID | Müşteri günlük işlem frekansı |
| 5 | `customer_tx_freq_7d` | CUSTOMER_ID | Müşteri haftalık işlem frekansı |
| 6 | `terminal_tx_freq_1d` | TERMINAL_ID | Terminal günlük işlem frekansı |
| 7 | `terminal_tx_freq_7d` | TERMINAL_ID | Terminal haftalık işlem frekansı |
| 8 | `terminal_risk_1d` | TERMINAL_ID | Terminal günlük fraud oranı |
| 9 | `terminal_risk_7d` | TERMINAL_ID | Terminal haftalık fraud oranı |
| 10 | `customer_avg_amount_7d` | CUSTOMER_ID | Müşteri 7 gün ortalama tutar |
| 11 | `amount_to_customer_avg_ratio` | Hesaplanan | Tutar / Müşteri ortalaması |
| 12 | `is_weekend` | TX_TIME_DAYS | Hafta sonu göstergesi |
| 13 | `customer_unique_terminals_7d` | CUSTOMER_ID | **S5 imzası:** Farklı terminal sayısı |
| 14 | `terminal_unique_customers_7d` | TERMINAL_ID | **S4 imzası:** Farklı müşteri sayısı |
| 15-16 | XGBoost featureları | Çeşitli | Scaler sonrası eklenen |

### Düğüm Özellikleri (Node Features — 5 boyut)

| # | Feature | Kaynak |
|:-:|---------|--------|
| 1 | Ortalama işlem tutarı | Train verisi |
| 2 | İşlem frekansı | Train verisi |
| 3 | Fraud oranı | Train verisi |
| 4 | Aktif gün sayısı | Train verisi |
| 5 | Düğüm tipi | 0=müşteri, 1=terminal |

---

## 4. Mesaj İletimi Stratejisi

```
SAGE (Katman 1):
  → mp_edge_index: 3,509,378 çift yönlü kenar
  → DropEdge: %15 rastgele kenar silme (her epoch farklı)
  → Amaç: Geniş topolojik tarama, çete üyeleri birbirini görür

GATv2 (Katman 2-3):
  → edge_index: 1,754,689 tek yönlü kenar (Müşteri → Terminal)
  → edge_attr: 16 boyutlu kenar özellikleri → attention hesaplamasında kullanılır
  → Amaç: Şüpheli bağlantılara seçici odaklanma
```

**Neden ayrı?** GATv2'yi 3.5M çift yönlü kenarla çalıştırmak
12GB VRAM'i aşıyordu. SAGE ucuz (mean aggregation), GATv2 pahalı
(attention × edge_dim × heads). İş bölümü hem bellek güvenliği
hem de mimari doğruluk sağlıyor.

---

## 5. Production Sonuçları (Deney 10)

### XGBoost vs GNN Karşılaştırması

| Senaryo | XGB AUPRC | GNN AUPRC | Lift | XGB AUROC | GNN AUROC |
|---------|:---------:|:---------:|:----:|:---------:|:---------:|
| S1 (Yüksek Tutar) | 0.7636 | **0.8135** | +6.5% | 0.9904 | 0.9990 |
| S2 (Terminal Komp.) | 0.0050 | 0.0058 | +15.8% | 0.4678 | 0.4817 |
| S3 (Hesap Çalma) | 0.7508 | **0.8297** | +10.5% | 0.9347 | **0.9622** |
| S4 (Organize Çete) | 0.2052 | **0.2938** | **+43.1%** | 0.7136 | **0.8257** |
| S5 (Kurye Ağı) | 0.4078 | **0.4383** | +7.5% | 0.8175 | **0.8754** |

### Eğitim Metrikleri

| Metrik | Değer |
|--------|:-----:|
| En iyi Val AUPRC | 0.3484 |
| En iyi Epoch | 144 / 150 |
| Eğitim Süresi | ~20 dakika (RTX 5070) |
| VRAM Kullanımı | ~6-7 GB / 12 GB |
| Parametre Sayısı | 148,674 |

---

## 6. Çıktılar

| Dosya | Boyut | Açıklama |
|-------|:-----:|----------|
| `data/processed/node_embeddings.pt` | [15000, 128] | DBSCAN kümeleme için düğüm vektörleri |
| `data/processed/test_predictions.csv` | 259,197 satır | Orion Dashboard beslemesi |

---

## 7. Çalıştırma

```bash
# Conda ortamını aktifle
conda activate data_simulator_env

# Eğitim + değerlendirme
cd src/sentinel
python train_golden_test.py

# Çıktılar otomatik kaydedilir:
#   data/processed/node_embeddings.pt
#   data/processed/test_predictions.csv
```

### Gereksinimler
- Python 3.x
- PyTorch + CUDA
- PyTorch Geometric
- NVIDIA GPU (12GB+ VRAM önerilir)
- XGBoost
- scikit-learn

---

## 8. Gelecek Yol Haritası

| Adım | Açıklama | Öncelik |
|------|----------|:-------:|
| Community Detection | node_embeddings.pt üzerinde DBSCAN kümeleme | Yüksek |
| Orion Dashboard | test_predictions.csv görselleştirmesi | Yüksek |
| Veri Ölçeği Artışı | 5K → 25K müşteri, hibrit modelin gerçek gücü | Orta |
| Attention Haritası | GATv2 attention ağırlıklarını dışa aktarma (XAI) | Orta |
| Temporal GNN | Dinamik graf: her gün yeni kenarlar eklenir | Düşük |
