# Project Serpico — Faz 3: İstihbarat Katmanı
## Community Detection & Orion Dashboard Planı

**Tarih:** 9 Nisan 2026  
**Durum:** 10. Deney production modeli onaylandı. Mimari evrim tamamlandı.  
**Sonraki Adım:** Modelin ürettiği embedding'leri istihbarata dönüştürmek.

---

## 1. Stratejik Önceliklendirme

```
Neden önce İstihbarat, sonra Scale-up?

  ┌──────────────────────┐
  │  Şu an elimizde:     │
  │  • 148K param model  │
  │  • 128d embeddings   │
  │  • Test predictions  │
  └──────────┬───────────┘
             │
   ┌─────────▼──────────┐     ┌─────────────────────┐
   │ A: İstihbarat      │     │ B: Scale-up         │
   │    Katmanı          │     │    (25K müşteri)     │
   │                     │     │                     │
   │ → Ürün demonst.    │     │ → Stres testi       │
   │ → Bankaya göster   │     │ → Performans artışı │
   │ → "Bataklığı       │     │ → 15M düğüme        │
   │    Kurutma" ispatı  │     │    ölçeklenme       │
   └──────────┬──────────┘     └─────────────────────┘
              │
              ▼
        ÖNCELİK: A
        
  Sebep: Motoru laboratuvarda test ettik. 
         Şimdi direksiyonu takıp "işte böyle
         çete buluyoruz" dememiz gerekiyor.
         Hız rekoru (scale-up) sonra.
```

---

## 2. Pipeline: Community Detection

### Genel Akış

```
node_embeddings.pt ──→ UMAP ──→ HDBSCAN ──→ Tehdit Ağları ──→ Orion
  (15K × 128d)        (boyut     (kümeleme)    (JSON/CSV)      (Dashboard)
                      indirgeme)
```

### Aşama A: Galaksi Haritası (Keşif)

**Amaç:** Tüm graf yapısını kuşbakışı görmek. Fraud yoğunluk bölgelerini
görsel olarak tespit etmek.

| Adım | İşlem | Detay |
|:----:|-------|-------|
| A1 | Embedding yükleme | `node_embeddings.pt` → [15000, 128] |
| A2 | UMAP (2D) | 128d → 2d (görselleştirme için) |
| A3 | Scatter plot | Tüm 15K düğüm, renk = fraud yoğunluğu |
| A4 | Düğüm tipi ayrımı | Müşteri (●) vs Terminal (▲) farklı şekil |

**Çıktı:** `data/processed/galaxy_map.html` (interaktif Plotly grafik)

**Beklenti:** S4 çete üyeleri ve terminalleri birbirine yakın kümeler
oluşturacak. S5 kurye müşterileri uzayda "dağınık ama bağlantılı"
görünecek.

---

### Aşama B: Tehdit Ağı Tespiti (Hedefli)

**Amaç:** Spesifik çete/kampanya kümelerini otomatik tespit etmek.

#### B1: Düğüm Şüphe Skoru Hesaplama

```python
# Model kenar seviyesinde tahmin yapıyor (TX_FRAUD=0 veya 1).
# Bunu düğüm seviyesine çevirmeliyiz.

# ⚠️ DATA LEAKAGE ÖNLEMİ:
# Sadece TEST SETİ tahminleri (test_predictions.csv) kullanılır.
# Train/Val tahminleri kullanmak = model ezberlediği kenarlardan
# şüphe skoru hesaplamak = leakage.
#
# Node embeddings ise tüm graf üzerinden hesaplanır (leakage değil,
# çünkü GNN yapısal bilgi kullanır, etiketleri değil).

# Her düğüm için: o düğüme dokunan TEST kenarlarının fraud
# olasılığının ortalaması = "şüphe skoru"
node_suspicion[customer_id] = mean(fraud_prob for TEST edges of customer)
node_suspicion[terminal_id] = mean(fraud_prob for TEST edges of terminal)
```

> **Neden doğrudan TX_FRAUD=1 filtreleme yapmıyoruz?**
> 
> Model kenar (işlem) seviyesinde tahmin yapar, düğüm (kişi)
> seviyesinde değil. Bir müşterinin 350 işleminden 3'ü fraud
> olabilir — bu onu otomatik "fraud düğümü" yapmaz. Bunun yerine
> sürekli bir şüphe skoru hesaplayarak gri bölgedeki düğümleri de
> yakalıyoruz.
> 
> Ayrıca: Henüz fraud yapmamış ama çete yapısında yer alan
> "uyuyan hücreler" embedding uzayında zaten çete üyelerine yakın
> konumlanır. Binary filtreleme bunları kaçırır.

#### B2: Kümeleme Adaylarını Belirleme

```python
# Eşik üstü şüpheli düğümler
suspicious = nodes[node_suspicion > threshold]

# + 1-hop komşuları (ortak terminalleri yakalamak için)
# Neden? Kümeleme embedding'de zaten komşuluk bilgisini kodlar.
# Ama ÇIKTIDA ortak terminal bilgisini göstermek için 
# komşuları da bilmemiz gerekiyor.
candidates = suspicious ∪ neighbors(suspicious)
```

#### B3: Boyut İndirgeme (UMAP)

```python
# 128d → 10d (kümeleme için — boyutluluk lanetini önler)
# 128d → 2d  (görselleştirme için — scatter plot)
umap_10d = UMAP(n_components=10, metric='cosine').fit_transform(embeddings)
umap_2d  = UMAP(n_components=2,  metric='cosine').fit_transform(embeddings)
```

> **Neden doğrudan 128d üzerinde kümeleme yapmıyoruz?**
> 
> "Boyutluluk Laneti": 128 boyutta Öklid mesafeleri neredeyse
> eşitleniyor. Tüm noktalar birbirine "eşit uzaklıkta" görünüyor.
> DBSCAN/HDBSCAN'ın epsilon/yoğunluk parametreleri anlamsızlaşıyor.
> 
> UMAP yerel yapıyı koruyarak boyut indirger — graf embedding'leri
> için ideal.

#### B4: HDBSCAN Kümeleme

```python
# HDBSCAN (DBSCAN değil!)
clusterer = HDBSCAN(
    min_cluster_size=3,    # En küçük çete = 3 kişi
    min_samples=2,         # Gürültü toleransı
    metric='euclidean',    # UMAP çıktısı Öklid uyumlu
)
labels = clusterer.fit_predict(umap_10d[candidates])
```

> **Neden HDBSCAN, DBSCAN değil?**
> 
> | Özellik | DBSCAN | HDBSCAN |
> |---------|:------:|:-------:|
> | epsilon parametresi | Gerekli (hassas) | Gereksiz (adaptif) |
> | Farklı yoğunluklar | Tek eşik | Hiyerarşik |
> | S4 çetesi (3-5 kişi) | Epsilon çok küçük → bulamaz | ✅ Bulur |
> | S5 kampanyası (10-30) | Epsilon çok büyük → birleştirir | ✅ Bulur |
> | Gürültü yönetimi | Katı | Esnek |

#### B5: Tehdit Ağı Profilleme

Her küme için:

```python
threat_network = {
    "id": "TN-001",
    "type": "S4_organized_crime",  # Küme profiline göre otomatik sınıflandırma
    "confidence": 0.87,            # Ortalama fraud olasılığı
    "members": {
        "customers": [112, 847, 2003, 4501],
        "terminals": [7201, 8503],  # 1-hop komşulardan
    },
    "stats": {
        "total_transactions": 1247,
        "flagged_fraud": 89,
        "total_amount": 156430.50,
        "fraud_rate": 0.071,
        "active_period": "2025-08-15 → 2025-11-28",
    },
    "shared_terminals": [7201, 8503],  # Ortak terminal sayısı → S4 göstergesi
    "terminal_diversity": 12.5,        # Müşteri başı terminal çeşitliliği → S5 göstergesi
}
```

---

### Aşama C: Doğrulama (Ground Truth Karşılaştırma)

**Amaç:** HDBSCAN kümelerinin gerçek GANG_ID'lerle ne kadar örtüştüğünü ölçmek.

| Metrik | Açıklama | Hedef |
|--------|----------|:-----:|
| **Adjusted Rand Index (ARI)** | Küme-etiket uyumu (şansa göre düzeltilmiş) | > 0.5 |
| **Küme Saflığı (Purity)** | Her kümedeki baskın GANG_ID oranı | > 0.7 |
| **Fraud Yoğunluğu** | Her kümedeki fraud kenar oranı | S4/S5 kümeleri > %5 |
| **Silhouette Score** | Kümelerin ayrışma kalitesi | > 0.3 |
| **Coverage** | Gerçek çetelerin kaçı en az 1 kümeyle eşleşti | > %80 |

**Doğrulama kaynağı:** Simülatörün `generate_data.py`'deki `GANG_ID`
bilgisi test verisinden çekilecek.

---

### Aşama D: Dışa Aktarma (Orion Dashboard Beslemesi)

| Çıktı Dosyası | Format | İçerik |
|---------------|--------|--------|
| `threat_networks.json` | JSON | Her tehdit ağının profili |
| `galaxy_map_2d.csv` | CSV | Tüm düğümlerin 2D koordinatları + metadata |
| `cluster_summary.csv` | CSV | Küme bazlı özet istatistikler |
| `galaxy_map.html` | HTML | İnteraktif Plotly görselleştirme |

---

## 3. Dosya Yapısı

```
src/sentinel/
├── community_detection.py     # Ana pipeline scripti
├── model.py                   # SentinelV3 (mevcut)
├── feature_engineering.py     # V4 featurelar (mevcut)
├── train_golden_test.py       # Eğitim pipeline (mevcut)
└── loss_functions.py          # FocalLoss (mevcut)

data/processed/
├── node_embeddings.pt         # Girdi (mevcut — 15K × 128d)
├── test_predictions.csv       # Girdi (mevcut — 259K satır)
├── threat_networks.json       # Çıktı → Orion
├── galaxy_map_2d.csv          # Çıktı → Orion
├── cluster_summary.csv        # Çıktı → Orion
└── galaxy_map.html            # Çıktı → görselleştirme
```

---

## 4. Gerekli Kütüphaneler

```
umap-learn          # UMAP boyut indirgeme
hdbscan             # Hiyerarşik yoğunluk kümeleme
plotly              # İnteraktif görselleştirme
scikit-learn        # ARI, Silhouette Score
```

---

## 5. Başarı Kriterleri

| Kriter | Açıklama | Hedef |
|--------|----------|:-----:|
| Galaksi haritasında görsel ayrışma | S4 çete üyeleri kümeleşmeli | Görsel onay |
| ARI > 0.5 | Kümeler çetelerle anlamlı örtüşme | > 0.5 |
| En az %80 çete coverage | Gerçek çetelerin büyük çoğunluğu tespit edilmeli | > %80 |
| JSON çıktı tutarlılığı | Orion Dashboard'un doğrudan tüketebileceği format | Otomatik test |
| Çalıştırma süresi | Pipeline uçtan uca < 2 dakika | < 120s |

---

## 6. Sonraki Adımlar (Bu Plan Sonrası)

| Sıra | Adım | Bağımlılık |
|:----:|------|-----------|
| 1 | `community_detection.py` kodlama | Bu plan onayı |
| 2 | Galaksi haritası görselleştirme | Adım 1 |
| 3 | HDBSCAN doğrulama (ARI) | Adım 1 |
| 4 | Orion Dashboard entegrasyonu | Adım 1-3 |
| 5 | Scale-up (25K müşteri) | Adım 4 tamamlandıktan sonra |

---

## 7. Risk ve Azaltma

| Risk | Olasılık | Etki | Azaltma |
|------|:--------:|:----:|---------|
| UMAP/HDBSCAN kütüphane uyumsuzluğu | Düşük | Orta | conda install ile yönet |
| Embedding'ler kümelenmiyor (düz dağılım) | Orta | Yüksek | UMAP parametrelerini ayarla (n_neighbors, min_dist) |
| ARI düşük çıkıyor | Orta | Orta | Küme saflığı + fraud yoğunluğu alternatif metrikler |
| GANG_ID test verisinde mevcut değil | Düşük | Yüksek | Simülatörden fraud_scenario bilgisini kullan |
