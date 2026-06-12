# ORION Dashboard v1.0 — Mevcut İşlevler
## Project Serpico Fraud İstihbarat Paneli

---

## Genel Bakış

ORION, Sentinel GNN modelinin ürettiği tehdit ağı verilerini
interaktif olarak görselleştiren bir Streamlit tabanlı web paneldir.

- **Teknoloji:** Streamlit + Plotly + NetworkX
- **Ortam:** `orion_dashboard_env` (Python 3.11)
- **Çalıştırma:** `streamlit run src/orion/orion.py`
- **Adres:** `http://localhost:8501`
- **Dil:** Türkçe
- **Tema:** Koyu uzay teması + glassmorphism

---

## Bileşenler

### 1. KPI Kartları (Üst Bar)

Dört glassmorphism metrik kartı ile anlık durum özeti:

| Kart | Değer | Kaynak |
|------|-------|--------|
| 🚨 Tehdit Ağı | 73 | `threat_networks.json` → dizi uzunluğu |
| 🎯 Kapsama Oranı | %56 (14/25 çete) | `metrics.coverage` |
| 💰 Risk Tutarı | ₺1.4M | Tüm kümelerin `total_amount` toplamı |
| 📊 Kümeleme Kalitesi (ARI) | 0.019 | `metrics.ARI` |

**Teknik:** `st.metric()` + custom CSS glassmorphism efekti.

---

### 2. Sidebar — Filtreler

Üç reaktif filtre ile tehdit ağı listesini daraltma:

| Filtre | Tip | Varsayılan | Etki |
|--------|-----|:----------:|------|
| Tehdit Tipi | Dropdown | Tümü | S4/S5/Bilinmiyor filtreleme |
| Min. Fraud Oranı (%) | Slider | 0 | Alt eşik fraud yoğunluğu |
| Min. Üye Sayısı | Slider | 3 | En az X müşterili kümeler |

Filtreler değiştiğinde tüm bileşenler (liste, harita, detay) reaktif olarak güncellenir.

---

### 3. Sidebar — Tehdit Ağı Listesi

Filtrelere uyan tehdit ağlarının fraud yoğunluğuna göre sıralı listesi.

**Format:** `[Risk Emoji] K[ID] | [Tip] | [Fraud%] | [Üye Sayısı]`

**Risk Seviyeleri:**
- 🔴 **Kritik:** Fraud ≥ %10
- 🟠 **Yüksek:** Fraud ≥ %5
- 🟡 **Orta:** Fraud ≥ %2
- 🟢 **Düşük:** Fraud < %2

**Etkileşim:** Bir ağı seçmek → Galaksi Haritası'nda vurgu + Detay sekmesi güncellenir.

---

### 4. Tab 1 — Galaksi Haritası (UMAP 2D)

5.000 müşterinin UMAP 2D uzayında interaktif scatter plot görselleştirmesi.

**Katmanlar:**
1. **Normal Müşteriler:** Küçük (3px), gri-sarı-kırmızı gradient (şüphe skoruna göre), %40 opaklık
2. **Diğer Tehdit Ağları:** Orta (6px), gökkuşağı renk skalası (küme numarasına göre)
3. **Seçili Küme:** Büyük (14px), kırmızı, beyaz kenarlık, müşteri ID etiketi görünür

**Etkileşimler:**
- 🔍 Zoom in/out (scroll veya butonlar)
- ✋ Pan (sürükle)
- 📌 Hover → Müşteri ID, şüphe skoru, küme numarası
- 📊 Renk skalası → Şüphe Skoru güç çubuğu (sağ taraf)

**Teknik:** `plotly.graph_objects.Scattergl` (WebGL — 5K nokta performanslı).

---

### 5. Tab 2 — Tehdit Ağı Detayı

Seçilen kümenin tam profili, üç bölümde:

#### 5a. Özet Kartlar

| Kart | İçerik |
|------|--------|
| Tehdit Tipi | 🕸️ Organize Çete / 🏃 Kurye Ağı / ❓ Bilinmiyor |
| Üye Sayısı | X Müşteri |
| Fraud Yoğunluğu | %X.X (renkli — kırmızı/turuncu) |
| Risk Tutarı | ₺X.XK formatında |

Ek bilgiler: Saflık (%), Gang ID, Aktif Dönem, İşlem Sayısı.

#### 5b. Müşteri-Terminal Ağ Grafı

NetworkX bipartite layout ile Plotly üzerinde çizilen interaktif graf:

- **Sol taraf:** Müşteri düğümleri (mavi daireler, `M-XXXX` etiketi)
- **Sağ taraf:** Terminal düğümleri (üçgen, yeşil=temiz / kırmızı=riskli)
- **Kenarlar:** Kalınlık = işlem sayısı, renk = fraud olasılığı (kırmızı = yüksek)
- **Kısıtlama:** En çok kullanılan 15 terminal gösterilir (performans)

#### 5c. İşlem Tablosu

Seçilen kümenin müşterilerine ait test işlemleri (en şüpheliden sıralı, max 50 satır):

| Kolon | Tip | Açıklama |
|-------|-----|----------|
| Gün | Sayı | İşlem günü (156-182) |
| Müşteri | ID | Müşteri numarası |
| Terminal | ID | Terminal numarası |
| Tutar (₺) | Para | `₺X.XX` formatında |
| Fraud | Checkbox | Gerçek fraud etiketi |
| GNN Prob | Progress Bar | Modelin fraud olasılığı tahmini (0-1) |

**Teknik:** `st.dataframe()` + `column_config` (ProgressColumn, NumberColumn, CheckboxColumn).

---

### 6. Tab 3 — Senaryo Analizi

10. Deney (Production Model) sonuçlarından GNN vs XGBoost karşılaştırması.

**İki yan yana bar chart:**
- **Sol:** AUPRC (Hassasiyet-Geri Çağırma)
- **Sağ:** AUROC (Ayırt Etme Gücü)

**Senaryolar:** S1 (Yüksek Tutar), S2 (Comp. Terminal), S3 (Hesap Çalma), S4 (Organize Çete), S5 (Kurye Ağı)

**Vurgu:** S4'te GNN'in +43% AUPRC üstünlüğü annotasyon ile işaretli.

---

## Veri Akışı

```
data/processed/
├── threat_networks.json   ──→  KPI + Tehdit Listesi + Detay
├── galaxy_map_2d.csv      ──→  Galaksi Haritası
├── cluster_summary.csv    ──→  (yedek, henüz kullanılmıyor)
└── test_predictions.csv   ──→  İşlem Tablosu + Ağ Grafı
                                (@st.cache_data ile bellekte,
                                 istemciye sadece seçili küme)
```

---

## Dosya Yapısı

```
src/orion/
├── .streamlit/config.toml       # Tema konfigürasyonu
├── assets/style.css             # Custom CSS (glassmorphism, renkler)
├── utils/
│   ├── data_loader.py           # Cache'li veri yükleme
│   └── formatters.py            # TL, %, renk formatlama
├── components/
│   ├── kpi_cards.py             # KPI kartları
│   ├── galaxy_map.py            # Plotly UMAP scatter
│   ├── threat_detail.py         # Ağ grafı + işlem tablosu
│   └── scenario_chart.py        # GNN vs XGBoost bar chart
└── orion.py                     # Ana Streamlit uygulaması
```

---

## Bilinen Durumlar ve Gelecek İyileştirmeler

| Durum | Açıklama | Öncelik |
|-------|----------|:-------:|
| Harita başlığında "undefined" | Plotly title parametresi None ama trace ismi gösterilmiyor | Düşük |
| Font Google Fonts'tan yükleniyor | Offline kullanımda Inter/JetBrains Mono görünmeyebilir | Düşük |
| Senaryo verileri hardcoded | `scenario_chart.py` içinde sabit değerler | Orta |
| Gerçek zamanlı veri yok | Statik dosyalardan okunuyor, canlı prediction yok | Gelecek |
| Dışa aktarma butonu yok | Küme raporunu PDF/CSV olarak indirme | Gelecek |
| Kullanıcı kimlik doğrulama yok | Streamlit Community tek kullanıcılı | Gelecek |
