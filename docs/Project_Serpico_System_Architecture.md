# Project Serpico — Uçtan Uca Sistem Mimarisi

> **Versiyon:** 2.0 | **Tarih:** 8 Nisan 2026
> **Durum:** Nihai Mutabakat Sonrası — Kodlamaya Hazır

---

## 1. Projenin Misyonu

### 1.1 Problem Tanımı

Geleneksel dolandırıcılık tespit sistemleri her işlemi bağımsız bir veri satırı olarak değerlendirir. Bu yaklaşım bireysel anomalileri (yüksek tutar, çalıntı kart) yakalayabilir ancak **organize suç yapılarını** — birden fazla müşteri ve terminalin koordineli kullandığı şebekeleri — tespit edemez. Çünkü organize suçun kanıtı tek bir satırda değil, satırlar **arasındaki ilişki örüntüsünde** gizlidir.

### 1.2 Paradigma Kayması: Reaktiften Proaktife

| Boyut | Reaktif Yaklaşım (XGBoost) | Proaktif Yaklaşım (GNN — Serpico) |
|-------|----------------------------|-----------------------------------|
| **Veri Görüşü** | Her işlem bağımsız bir satır | Her işlem grafın bir kenarı |
| **Hedef** | Tekil şüpheli işlem tespiti | Organize suç altyapısı tespiti |
| **Metafor** | Sinek avlamak | Bataklığı kurutmak |
| **Çıktı** | İşlem bazlı alert listesi | Tehdit Ağı haritası |
| **Aksiyon** | Kartı blokla → 1 mağdur kurtulur | Terminali blokla → 100 potansiyel mağdur korunur |
| **Zamanlama** | Suç gerçekleştikten sonra (post-facto) | Suç altyapısı aktifken (in-progress) |

### 1.3 GNN'in Topolojik Üstünlüğü

"5 müşterinin aynı 3 terminali koordineli kullanması" bilgisi:

- **XGBoost'ta:** `customer_tx_freq`, `terminal_tx_freq` gibi toplu istatistiklere indirgenir. 5 müşterinin aynı 3 terminale gittiği bilgisi, her satırdaki frekans sayacına dağılır ve **yapı kaybolur.**
- **GNN'de (GraphSAGE):** 3-hop mesaj iletimi ile her düğüm, komşularının komşularının bilgisini alır. Bipartite yoğunluk doğrudan öğrenilir, **yapı korunur.**

### 1.4 Akademik Pozisyonlama

Projenin tezi "GNN her zaman üstündür" değildir. Doğru pozisyon:

- **S1/S2/S3** (bireysel anomaliler) → XGBoost yeterlidir
- **S4/S5** (organize topolojik yapılar) → GNN gereklidir
- **Sonuç:** Komplementer mimari — XGBoost bireysel tehditleri, GNN organize yapıları yakalar

Bu pozisyon, "Altın Test" ile nicel olarak kanıtlanacaktır (Bölüm 6).

---

## 2. Uçtan Uca Veri Mimarisi

### 2.1 Veri Akış Diyagramı

```
┌─────────────────────────────────────────────────────────────────┐
│                    SİMÜLATÖR KATMANI                            │
│  generate_dataset() → 5000 müşteri, 10000 terminal, ~1.7M tx   │
│  add_frauds()       → S1/S2/S3 (mevcut) + S4/S5 (yeni)        │
│  Çıktı: transactions_df + gang_profiles.pkl                     │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ÖZELLİK MÜHENDİSLİĞİ                        │
│  engineer_edge_features() → 14 kenar özelliği (temporal-safe)   │
│  compute_node_features()  → 5 düğüm özelliği (train-only)      │
│  scale_features_train_only() → StandardScaler (train-only fit)  │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    GRAF OLUŞTURMA                                │
│  Düğümler: [0..4999] = müşteriler, [5000..14999] = terminaller  │
│  Kenarlar: CUSTOMER_ID → TERMINAL_ID + num_customers offset     │
│  PyG Data: x, edge_index, edge_attr, y, train/val/test_mask     │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MODEL EĞİTİMİ (SENTINEL)                     │
│  LinkNeighborLoader → mini-batch (1024 kenar/batch)             │
│  3-Layer GraphSAGE + Residual + MLP → Focal Loss (γ=2)         │
│  ReduceLROnPlateau + Early Stopping (patience=15)               │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    İSTİHBARAT KATMANI                            │
│  return_embeddings=True → 128-dim düğüm vektörleri              │
│  Fraud-adjacent subgraph extraction → DBSCAN kümeleme           │
│  Çıktı: Tehdit Ağı profilleri (TN-001, TN-002, ...)            │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ORİON DASHBOARD                               │
│  Macro: KPI kartları → Meso: Tehdit listesi → Micro: Alt-graf  │
│  Analist aksiyonu: Terminal bloklama → PLP hesaplama             │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Veri Dengesizliği Korunması

Fraud oranları kasıtlı olarak düşük tutulur (gerçek dünya: %0.1-1.0):

| Senaryo | Hedef Fraud Oranı | Gerekçe |
|---------|:-----------------:|---------|
| S1-S3 (mevcut) | ~%1-2 | Handbook referans değerleri |
| S4 (organize çete) | %0.3-0.5 | Nadir ama öğrenilebilir |
| S5 (kurye ağı) | %0.1-0.3 | Çok nadir ama topolojik sinyal güçlü |

Focal Loss (γ=2) ve dinamik sınıf ağırlıkları (`alpha = num_normal/num_fraud`) ile dengesizlik yönetilir.

### 2.3 Anti-Overfitting ve Data Leakage Önlemleri

#### 2.3.1 Hijacking/Replacement Stratejisi (Degree Conservation)

S4 ve S5 senaryolarında yeni işlem satırı **eklenmez.** Mevcut normal işlemler "kaçırılır" (hijack):

```
Ekleme (Additive) yaklaşımı ❌:
    Normal: 3 işlem/gün → Fraud ekle → 5 işlem/gün
    Sorun: customer_tx_freq_1d spike → XGBoost yakalar

Değiştirme (Replacement) yaklaşımı ✅:
    Normal: 3 işlem/gün → 1 tanesini hijack et → hâlâ 3 işlem/gün
    Sonuç: customer_tx_freq_1d değişmez → XGBoost kör
```

Bu strateji, degree conservation'ı mekanik olarak garanti eder.

#### 2.3.2 Contextual Edges (Bağlamsal Kenarlar)

S5 senaryosunda "ısınma" işlemleri oluşturulur:

- `TX_FRAUD = 0` (yasal işlem, dolandırıcılık değil)
- `TX_FRAUD_SCENARIO = 5` (çetenin ayak izi)
- `GANG_ID = 5001+` (bağlam bilgisi)

Bu etiketleme, modelin eğitiminde bu işlemleri "normal" olarak görmesini sağlar ancak evaluation ve Orion'da çetenin hikâyesini tamamlar.

#### 2.3.3 Implicit Topology Learning (Örtük Topoloji Öğrenimi)

Topolojik bilgiyi açık feature olarak eklemek **yasaktır:**

| Feature Tipi | Örnek | Eklensin mi? | Neden |
|-------------|-------|:------------:|-------|
| İstatistiksel | `amount_zscore`, `tx_freq_1d` | ✅ | Adil yarış |
| Topolojik (explicit) | `clustering_coefficient`, `is_new_terminal` | ❌ | XGBoost da faydalanır |
| Topolojik (implicit) | Bipartite yoğunluk, komşu overlap | GNN öğrensin | 3-hop message passing |

#### 2.3.4 Data Leakage Kontrol Listesi

| Kontrol | Durum | Mekanizma |
|---------|:-----:|-----------|
| TX_FRAUD_SCENARIO feature'larda yok | ✅ | ENGINEERED_FEATURES listesine dahil değil |
| GANG_ID feature'larda yok | ✅ | Sadece gang_profiles.pkl'de |
| Train/Val/Test split temporal | ✅ | İlk %70 train, %15 val, %15 test |
| Scaler sadece train'e fit | ✅ | `scale_features_train_only()` |
| Node features sadece train'den | ✅ | `compute_node_features(train_mask)` |
| Rolling features closed='left' | ✅ | Mevcut satır hariç pencere |
| Train/test çeteleri farklı üyelerden | ✅ | Aynı müşteri farklı dönemlerde |

---

## 3. Model Mimarisi (Sentinel)

### 3.1 GraphSAGE Pipeline

```
Girdi → [Linear 5→128] → ReLU → Dropout(0.4)

Katman 1: SAGEConv(128→128) → BatchNorm → ReLU → Dropout → Residual ⊕
Katman 2: SAGEConv(128→128) → BatchNorm → ReLU → Dropout → Residual ⊕
Katman 3: SAGEConv(128→128) → BatchNorm → ReLU → Dropout → Residual ⊕

→ Node Embeddings (128-dim)
→ source_embed ⊕ target_embed ⊕ edge_features (128+128+14 = 270-dim)
→ MLP [270 → 128 → 64 → 2] → fraud/normal logitler
```

**Neden 3 katman?** S4 çetesi en fazla ~12 müşteri × ~5 terminal. 3-hop mesaj iletimi, bir çete üyesinden çıkıp → çete terminaline → başka çete üyesine → onun nereyle bağlantılı olduğuna ulaşır. Bu, bipartite clique yapısını fully-connected olarak kapsar.

**Komşu Örnekleme:** `[15, 10, 5]` — azalan fan-out. İlk katmanda geniş komşuluk, derinlere indikçe daraltma.

### 3.2 Embedding Extraction

```python
def forward(self, x, edge_index, edge_label_index, edge_features,
            return_embeddings=False):
    # ... GNN katmanları (mevcut) ...
    # x artık 128-dim node embedding

    if return_embeddings:
        return x  # [num_nodes, 128]

    source_embed = x[edge_label_index[0]]
    target_embed = x[edge_label_index[1]]
    combined = torch.cat([source_embed, target_embed, edge_features], dim=-1)
    return self.classifier(combined)
```

Eğitim sırasında: kenar tahminleri (mevcut davranış). Analiz sırasında: düğüm embedding'leri (kümeleme için).

### 3.3 Eğitim Stratejisi

| Parametre | Değer | Gerekçe |
|-----------|-------|---------|
| Batch size | 1024 | Bellek/hız dengesi |
| Learning rate | 0.001 | ReduceLROnPlateau ile adaptif |
| Dropout | 0.4 | Regularization |
| Loss | Focal Loss (γ=2, α=dynamic) | Class imbalance |
| Early stopping | patience=15 | Overfitting önlemi |
| Gradient clipping | max_norm=1.0 | Kararlılık |

---

## 4. İstihbarat Katmanı (Intelligence Layer)

### 4.1 İki Aşamalı Tehdit Ağı Keşfi

**Aşama 1 — Şüpheli Bölge Çıkarımı:**
1. Modelden kenar tahminlerini al (fraud olasılıkları)
2. `fraud_prob > threshold` olan kenarların uç düğümlerini topla
3. Bu düğümlerin 1-hop komşuluğunu genişlet → şüpheli alt-graf

**Aşama 2 — DBSCAN Kümeleme:**
1. Şüpheli düğümlerin 128-dim embedding'lerini al
2. DBSCAN uygula (küme sayısı otomatik)
3. Her küme = bir Tehdit Ağı
4. Gürültü noktaları (cluster=-1) = tekil anomali (S1/S2/S3)

**Neden DBSCAN?**
- Küme sayısı bilinmiyor → K-Means uygunsuz
- Gürültü noktaları doğal ayrılır → false positive ↓
- Parametrik hassasiyet analizi ile stabil kümeler raporlanır

### 4.2 Embedding Ayrışma Doğrulaması

Community detection'ın çalışması, aynı çete üyelerinin **benzer embedding'lere** sahip olmasına bağlıdır. Bu bir hipotezdir ve doğrulanmalıdır:

```python
from sklearn.metrics import silhouette_score
# Hedef: Silhouette > 0.3 (anlamlı), > 0.5 (güçlü)
```

Başarısız olması durumunda yedek strateji: contrastive loss ile embedding uzayında çete üyelerini yakınlaştırma (sadece ablation study olarak).

---

## 5. Operasyonel Arayüz (Orion Dashboard)

### 5.1 Huni Yaklaşımı

```
MAKRO (Dashboard)
├── KPI: Aktif Tehdit Ağı Sayısı, Toplam Risk Tutarı, Model AUPRC
│
├── MESO (Tehdit Listesi)
│   ├── TN-001: Organize Halka — 8C × 5T, ₺12.340, Risk: 0.94
│   ├── TN-002: Kurye Ağı    — 4C × 6T, ₺8.200,  Risk: 0.87
│   └── ...
│
└── MİKRO (Alt-Graf Detayı)
    ├── İnteraktif graf görselleştirme (müşteri/terminal düğümleri)
    ├── Kırmızı kenarlar = fraud, Gri kenarlar = ısınma (contextual)
    ├── Zaman çizelgesi (çete aktivite takvimi)
    └── [🚫 Terminalleri Blokla] → PLP hesaplama
```

### 5.2 Terminal Bloklama ve İş Değeri

**Endüstri referansları:** Visa VMSS, Mastercard MATCH, Stripe Radar — tümü terminal/merchant bazlı bloklama kullanır.

**PLP (Potential Loss Prevented) formülü:**
```
PLP = (kalan_kampanya_günleri / toplam_kampanya_günleri) × toplam_fraud_tutarı
```

**Proaktif vs Reaktif fark:**
- Reaktif: İşlem reddedildi → şikâyet → inceleme → 2 hafta sonra bloklama → ~100 mağdur
- Proaktif (Serpico): GNN ağı tespit etti → analist inceledi → aynı gün bloklama → 0 yeni mağdur

---

## 6. Değerlendirme Çerçevesi (Evaluation Framework)

### 6.1 Altın Test — GNN Zorunluluk Kanıtı

```
Deney Düzeni:
    Aynı veri, aynı 14 edge + 5 node feature.
    Model A: XGBoost (feature'ları düz tablo olarak alır)
    Model B: GNN (feature'lar + graf topolojisi)

Beklenen Sonuç (S4/S5 özelinde):
    XGBoost AUC ≈ 0.55 - 0.70
    GNN AUC     > 0.85

Not: S1/S2/S3'te iki modelin benzer performans göstermesi beklenir ve savunulabilir.
```

### 6.2 Kümeleme Başarısı

| Metrik | Açıklama | Hedef |
|--------|----------|:-----:|
| Adjusted Rand Index (ARI) | Tahmin küme vs gerçek GANG_ID | > 0.6 |
| Normalized Mutual Info (NMI) | Karşılıklı bilgi | > 0.5 |
| Silhouette Score | Embedding ayrışması | > 0.3 |

### 6.3 Circular Reasoning Savunması

1. Modele GANG_ID **asla** verilmez — sadece TX_FRAUD binary etiketi
2. Community detection **unsupervised** — etiket kullanmaz
3. Train/test çeteleri **farklı** müşteri ve terminallerden oluşur
4. Sentetik veri, fraud detection literatüründe standart yaklaşımdır

---

## 7. Bilinen Sınırlamalar

| Sınırlama | Etki | Gelecek Çalışma |
|-----------|------|-----------------|
| 15K düğüm ölçeği | Prototip | Mini-batch inference + ANN clustering |
| Sentetik veri | Gerçek dünya genellenemezliği | Gerçek banka verisiyle transfer learning |
| DBSCAN parametre hassasiyeti | Sonuç değişkenliği | HDBSCAN otomatik adaptasyon |
| Embedding ayrışma garantisi yok | Kümeleme başarısızlığı | Contrastive loss (ablation) |
