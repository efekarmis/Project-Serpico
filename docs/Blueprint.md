# Project Serpico — Nihai Sistem Tasarım Dokümanı (Blueprint)

> **Versiyon:** 1.0 | **Tarih:** 7 Nisan 2026
> **Rol:** Baş Sistem Mimarı & Dolandırıcılık Tespiti Uzmanı

---

## 1. Proje Felsefesi ve Misyonu

### 1.1 Reaktiften Proaktife Paradigma Kayması

| Boyut | Reaktif (XGBoost) | Proaktif (GNN — Serpico) |
|-------|-------------------|--------------------------|
| **Hedef** | Tekil şüpheli işlem | Organize suç altyapısı |
| **Metafor** | "Sinek avlamak" | "Bataklığı kurutmak" |
| **Çıktı** | İşlem bazlı alert | Tehdit Ağı haritası |
| **Aksiyon** | Kartı blokla (1 mağdur kurtulur) | Terminali blokla (100 potansiyel mağdur korunur) |
| **Zaman** | Suç sonrası (post-facto) | Suç altyapısı aktifken (in-progress) |

### 1.2 GNN'in Topolojik Üstünlüğü

XGBoost her işlemi **bağımsız bir satır** olarak görür — tablo üzerinde çalışır. GNN ise her işlemi **grafın bir kenarı** olarak görür ve komşuluk bilgisini mesaj iletimi (message passing) ile yayar.

**Kritik Fark:** "5 müşterinin aynı 3 terminali çapraz kullanması" bilgisi:
- XGBoost'ta → `customer_tx_freq`, `terminal_tx_freq` gibi aggregated istatistiklere indirgenir → **yapı kaybolur**
- GNN'de → 3-hop mesaj iletimi ile bipartite yoğunluk doğrudan öğrenilir → **yapı korunur**

### 1.3 Akademik Pozisyonlama

> [!WARNING]
> "GNN her zaman üstündür" iddiası savunulamaz. Doğru pozisyon:
> - S1/S2/S3 → XGBoost yeterli (bireysel anomaliler)
> - S4/S5 → GNN gerekli (organize topolojik yapılar)
> - Sonuç: **Komplementer mimari** — XGBoost bireysel, GNN organize tehditleri yakalar

---

## 2. Veri Simülasyon Stratejisi

### 2.1 Mevcut Senaryolar (S1-S3)

| Senaryo | Mekanizma | Tespit Kolaylığı | XGBoost? |
|---------|-----------|:-----------------:|:--------:|
| **S1** | `TX_AMOUNT > 220` | Çok kolay | ✅ Yeter |
| **S2** | Ele geçirilmiş terminal (28 gün) | Orta | ✅ Yeter |
| **S3** | Ele geçirilmiş hesap (tutar ×5) | Orta | ✅ Yeter |

### 2.2 Senaryo 4 — Organize Çete (Bipartite Clique)

**Konsept:** Bir grup müşteri, bir grup terminalde koordineli çapraz işlem yapar → bipartite yoğun alt-graf.

**Parametreler:**

| Parametre | Değer | Dağılım | Gerekçe |
|-----------|-------|---------|---------|
| Çete boyutu (müşteri) | 3-12 | LogNormal(μ=1.5, σ=0.5) | Sağa çarpık: küçük çeteler yaygın |
| Terminal sayısı | 2-5 | LogNormal(μ=0.7, σ=0.4) | Büyük terminal ağı nadir |
| Aylık çete sayısı | 0-5 | Poisson(λ=2) | Stokastik frekans |
| Edge retention | %50-80 | Uniform | Fuzzy clique (kusursuz değil) |
| Üye katılım oranı | %70-100 | Uniform | Absenteeism: bazı üyeler o gün katılmaz |
| Tutar aralığı | ₺20-150 | Uniform | Micro-structuring, S1 eşiğinin çok altı |
| Kampanya süresi | 1-3 gün | Uniform | Kısa patlama dönemleri |

**"Invisible Clique" Kuralları (XGBoost'u Kör Eden):**

```
KURAL 1: ∀ müşteri c ∈ çete:
    degree(c, gün_fraud) ≈ degree(c, gün_normal) ± σ
    → Çete işlem sayısı, normal günlük sayıdan sapmaz
    → customer_tx_freq_1d spike üretmez

KURAL 2: ∀ terminal t ∈ çete:
    degree(t, gün_fraud) ≈ degree(t, gün_normal) ± σ
    → Terminal aktivitesi normali aşmaz
    → terminal_tx_freq_1d spike üretmez

KURAL 3: Çete üyeleri o gün HEM normal HEM çete işlemi yapar
    → Sadece çete işlemleri TX_FRAUD=1
    → "Tüm işlemleri fraud" kısa yolu engellenir (label contamination önlemi)

KURAL 4: Her üye, çete terminallerinin %50-80'ini kullanır
    → Kusursuz bipartite clique oluşmaz (fuzzy clique)
```

### 2.3 Senaryo 5 — Kurye Ağı (Terminal Hopping)

**Konsept:** "Katır" müşteriler, kendi r=5 yarıçaplarının çok dışındaki terminallerde koordineli işlem yapar → mekansal sıçrama deseni.

**Parametreler:**

| Parametre | Değer | Dağılım | Gerekçe |
|-----------|-------|---------|---------|
| Katır sayısı (aylık) | 3-8 | Poisson(λ=5) | Stokastik |
| Sıçrama mesafesi | Kişiye özgü | `r × Uniform(3,8)` | Sabit 30 yerine stokastik |
| Kampanya süresi | 1-3 gün | Uniform | Tek gün constraint'ini kırar |
| Temporal jitter | 1-8 saat | Uniform | Aynı dakika yığılmasını önler |
| Tutar aralığı | ₺80-210 | Uniform | S1 altında ama orta-yüksek |
| Tekrar kullanım oranı | %30 | Bernoulli | Bazı katırlar tekrar seçilir |
| Ön ısınma (gradual infiltration) | 2-5 gün önceden | — | Kampanya öncesi yolüstü terminallerde 1-2 küçük işlem |

**Gradual Infiltration Mekanizması:**
```
Gün -3: Katır, mesafe 10-15'teki terminalde 1 küçük işlem (₺15) → normal
Gün -1: Katır, mesafe 15-25'teki terminalde 1 küçük işlem (₺20) → normal
Gün  0: Katır, mesafe >kişisel_eşik terminallerde 2-4 işlem (₺80-210) → FRAUD
```

### 2.4 Anti-Overfitting Savunma Katmanları

| Katman | Mekanizma | Hangi Riski Önler |
|--------|-----------|-------------------|
| **Stokastik Frekans** | Çete/katır sayısı Poisson dağılımlı | Takvim trendi ezberleme |
| **Stokastik Boyut** | LogNormal dağılımlı çete boyutu | Sabit boyut kalıbı |
| **Stokastik Mesafe** | Müşteriye özgü sıçrama eşiği | "Mesafe>30" basit kuralı |
| **Degree Conservation** | Fraud günü total degree ≈ normal gün | İstatistiksel spike |
| **Label Hygiene** | Üyeler hem normal hem fraud işlem yapar | Label contamination |
| **Fuzzy Clique** | Üye başına terminal subset + absenteeism | Kusursuz alt-graf ezberi |
| **Temporal Spread** | 1-3 güne yayılma + jitter | Günlük aggregation kuralı |
| **Gradual Infiltration** | Kampanya öncesi yolüstü işlemler | Ani komşuluk sıçraması |
| **Senaryo İzolasyonu** | S3 üyesi S4/S5'e atanmaz | Çakışan etiketler |

### 2.5 Senaryo Çakışma Matrisi

```
Kural: Bir müşteri aynı anda sadece BİR organize senaryoya ait olabilir.
       S1 (tutar bazlı) ve S2 (terminal bazlı) ile çakışma olabilir — sorun değil.
       S3 ↔ S4 ↔ S5 arası çakışma YASAK.

Uygulama:
    compromised_pool = set()  # S3+S4+S5 tarafından kullanılan müşteriler
    if customer_id in compromised_pool:
        continue  # Bu müşteri zaten başka senaryoda, atla
```

---

## 3. Model Mimarisi (Sentinel)

### 3.1 GraphSAGE Pipeline

```
Girdi → [Linear 5→128] → ReLU → Dropout(0.4)
     → [SAGEConv 128→128 + BN + ReLU + Dropout] × 3 (residual connections)
     → Node Embeddings (128-dim)
     → source ⊕ target ⊕ edge_features (128+128+14 = 270-dim)
     → MLP [270→128→64→2] → fraud/normal logits
```

**Komşu Örnekleme:** `[15, 10, 5]` — 3-hop, azalan fan-out.

### 3.2 Embedding Extraction (Gerekli model.py Değişikliği)

```python
def forward(self, x, edge_index, edge_label_index, edge_features,
            return_embeddings=False):
    # ... GNN katmanları (mevcut kod aynı) ...
    # x artık 128-dim node embedding

    if return_embeddings:
        return x  # [num_nodes, 128] — clustering için

    # Edge-level prediction (mevcut davranış)
    source_embed = x[edge_label_index[0]]
    target_embed = x[edge_label_index[1]]
    combined = torch.cat([source_embed, target_embed, edge_features], dim=-1)
    return self.classifier(combined)
```

### 3.3 Feature Engineering: Implicit vs Explicit Kuralı

> [!CAUTION]
> **Altın Kural:** Topolojik bilgiyi **açık feature olarak eklemeyin.** GNN'in 3-hop mesaj iletiminin bunu örtük olarak öğrenmesini bırakın. Explicit eklenen her topolojik feature, XGBoost'a da aynı avantajı verir.

| Feature Tipi | Örnek | Eklensin mi? | Neden |
|-------------|-------|:------------:|-------|
| İstatistiksel | `amount_zscore`, `tx_freq_1d` | ✅ Evet | Her iki model de kullanır — adil yarış |
| Topolojik (explicit) | `clustering_coefficient`, `is_new_terminal` | ❌ HAYIR | XGBoost da faydalanır → GNN avantajı kaybolur |
| Topolojik (implicit) | Bipartite yoğunluk, komşu overlap | GNN öğrensin | 3-hop message passing ile otomatik öğrenilir |

Mevcut 14 edge feature + 5 node feature **değişmeden** kalacak.

---

## 4. İstihbarat Pipeline'ı (Intelligence Layer)

### 4.1 İki Aşamalı Tehdit Ağı Keşfi

```
Aşama 1 — Şüpheli Bölge Çıkarımı:
    fraud_prob > threshold olan kenarların uç düğümlerini topla
    → Bu düğümlerin 1-hop komşuluğunu genişlet
    → "Şüpheli alt-graf" elde et

Aşama 2 — DBSCAN Kümeleme:
    Giriş: şüpheli düğümlerin 128-dim embedding'leri
    Çıkış: kümeler = Tehdit Ağları (GANG_ID tahminleri)
    Gürültü noktaları: cluster_id = -1 → tekil anomali (S1/S2/S3)
```

**Neden DBSCAN:**
- Küme sayısı bilinmiyor → K-Means uygunsuz
- Gürültü noktaları doğal ayrılır → false positive ↓
- Density-based → aynı çete üyelerinin benzer embedding'leri yakalanır

### 4.2 Tehdit Ağı Profil Çıkarımı

Her küme için otomatik hesaplanan metrikler:

```python
threat_network = {
    'network_id':       'TN-001',
    'type':             'Organized Ring' | 'Courier Network',  # S4 vs S5
    'n_customers':      len(cluster_customer_ids),
    'n_terminals':      len(cluster_terminal_ids),
    'n_fraud_edges':    count_fraud_predictions,
    'total_risk_amount': sum_fraud_amounts,
    'active_period':    (min_date, max_date),
    'center_terminal':  mode(terminal_ids),  # En çok bağlantılı terminal
    'risk_score':       mean(fraud_probabilities),
    'bipartite_density': actual_edges / possible_edges,
}
```

---

## 5. Operasyonel Arayüz (Orion Dashboard)

### 5.1 Huni Yaklaşımı: Macro → Meso → Micro

```
┌─ MAKRO (Dashboard) ──────────────────────────────────┐
│  KPI: Aktif Tehdit Ağı Sayısı | Toplam Risk | AUPRC  │
└──────────────────────────────────────────────────────┘
         │
┌─ MESO (Tehdit Listesi) ──────────────────────────────┐
│  TN-001: 8C × 5T, ₺12,340, Risk: 0.94  [🔍] [🚫]   │
│  TN-002: 5C × 3T, ₺5,200,  Risk: 0.87  [🔍] [🚫]   │
└──────────────────────────────────────────────────────┘
         │
┌─ MİKRO (Alt-Graf Görselleştirme) ────────────────────┐
│  İnteraktif graf: düğümler (C/T) + kenarlar           │
│  Zaman çizelgesi: çete aktivite takvimi               │
│  Aksiyon: [Terminalleri Blokla] → PLP hesaplama       │
└──────────────────────────────────────────────────────┘
```

### 5.2 Analist Aksiyonu: Terminal Bloklama

**Endüstri Validasyonu:** Visa VMSS, Mastercard MATCH, Stripe Radar, Adyen RevenueProtect — tümü terminal/merchant bazlı bloklama mekanizması kullanır.

**PLP (Potential Loss Prevented) Hesaplama:**
```
PLP = (kalan_kampanya_günleri / toplam_kampanya_günleri) × toplam_fraud_tutarı

Örnek: Çete 3 gün aktif, 1. gün tespit ve bloklama →
    PLP = (2/3) × ₺12,340 = ₺8,227 önlenen kayıp
```

---

## 6. Başarı Metrikleri (Evaluation Framework)

### 6.1 Altın Test — GNN Zorunluluk Kanıtı

```
Deney: Aynı veri, aynı feature'lar, iki model:
    XGBoost → 14 edge feature + 5 node feature (flatten)
    GNN     → 14 edge feature + 5 node feature + graf topolojisi

Hedef Sonuç (S4/S5 özelinde):
    XGBoost AUC  ≈ 0.55 - 0.70  (topoloji olmadan kör)
    GNN AUC      > 0.85          (topolojiyi öğrendi)

S1/S2/S3'te her iki model benzer performans gösterebilir — bu beklenen ve savunulabilir.
```

### 6.2 Kümeleme Başarısı

| Metrik | Açıklama | Hedef |
|--------|----------|:-----:|
| **Adjusted Rand Index (ARI)** | Tahmin edilen küme vs gerçek GANG_ID | > 0.6 |
| **Normalized Mutual Info (NMI)** | Küme-label karşılıklı bilgisi | > 0.5 |
| **Silhouette Score** | Embedding uzayında küme ayrışması | > 0.3 |

### 6.3 Finansal Etki (ROI)

```
Toplam PLP = Σ (her tespit edilen ağın PLP'si)
False Positive Maliyeti = yanlış bloklanan terminal × ortalama günlük ciro kaybı
Net ROI = Toplam PLP - FP Maliyeti
```

---

## 7. Savunma Stratejileri (Zayıf Halkalar)

### 7.1 🔴 Embedding Ayrışmama Riski

**Tehdit:** GNN, aynı çete üyelerini benzer embedding'lere map etmeyebilir.
**Savunma:**
- Simülasyon sonrası Silhouette Score testi (hedef > 0.3)
- Başarısız olursa: GNN son katmanına **contrastive loss** eklenerek aynı çetenin üyelerinin embedding'leri yakınlaştırılabilir (ancak bu GANG_ID kullanacağı için sadece ablation study olarak yapılmalı)

### 7.2 🔴 Circular Reasoning Eleştirisi

**Tehdit:** "Çeteleri siz ürettiniz, sonra buldunuz — self-fulfilling prophecy."
**Savunma:**
1. Model'e GANG_ID **asla** verilmiyor — sadece TX_FRAUD binary etiketi
2. Community detection tamamen **unsupervised** (etiket kullanmıyor)
3. Train ve test dönemindeki çeteler **farklı müşteri/terminallerden** oluşuyor
4. Sentetik veri kullanımı, fraud detection literatüründe standart bir yaklaşımdır (Fraud Detection Handbook, Le Borgne et al.)

### 7.3 🟡 Class Imbalance

**Tehdit:** S4+S5 fraud oranı çok düşük → model yok sayar; çok yüksek → gerçekçilik bozulur.
**Savunma:**
- S4: toplam işlemlerin %0.3-0.5'i
- S5: toplam işlemlerin %0.1-0.3'ü
- Focal Loss (γ=2) + class weights mevcut pipeline'da zaten uygulanıyor

### 7.4 🟡 DBSCAN Parametre Hassasiyeti

**Tehdit:** eps ve min_samples seçimi sonuçları dramatik değiştirir.
**Savunma:**
- eps = [0.3, 0.5, 0.7, 1.0, 1.5] için hassasiyet analizi
- "Stabil kümeler" raporlama: geniş eps aralığında var olan kümeler daha güvenilir
- HDBSCAN alternatifi: otomatik eps adaptasyonu

### 7.5 🟡 Veri Sızıntısı (Data Leakage) Kontrol Listesi

| Kontrol | Durum | Açıklama |
|---------|:-----:|----------|
| TX_FRAUD_SCENARIO feature'larda yok | ✅ | Sadece analiz/evaluation için |
| GANG_ID feature'larda yok | ✅ | Sadece ground truth evaluation |
| Train/Val/Test split temporal | ✅ | Zaman bazlı — gelecek sızmaz |
| Scaler sadece train'e fit | ✅ | `scale_features_train_only()` |
| Node features sadece train'den | ✅ | `compute_node_features(train_mask)` |
| Rolling features closed='left' | ✅ | Mevcut satır hariç |

---

## 8. Metadata Spesifikasyonu (Simülatör Çıktıları)

### 8.1 İşlem Tablosuna Eklenen Sütunlar

```python
'GANG_ID':        int   # -1 = çete yok, 4001+ = S4, 5001+ = S5
'GANG_START_DAY': int   # -1 = N/A
'GANG_END_DAY':   int   # -1 = N/A
```

### 8.2 Ayrı Çete Profil Dosyası (`gang_profiles.pkl`)

```python
columns = ['GANG_ID', 'SCENARIO', 'N_CUSTOMERS', 'N_TERMINALS',
           'CUSTOMER_IDS', 'TERMINAL_IDS', 'START_DAY', 'END_DAY',
           'N_FRAUD_TX', 'TOTAL_AMOUNT', 'CENTER_TERMINAL',
           'EDGE_DENSITY', 'AVG_HOP_DISTANCE']
```

> [!CAUTION]
> Bu metadata sütunları **kesinlikle** `ENGINEERED_FEATURES` listesine ve `NODE_FEATURE_COLS` listesine eklenmeyecek. Sadece evaluation notebook ve Orion dashboard tarafından kullanılacak.

---

> **Bu doküman, Project Serpico'nun teknik anayasasıdır. Tüm kodlama kararları bu Blueprint'e referans verilerek alınacaktır.**
