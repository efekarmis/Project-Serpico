# Project Serpico — Orion Dashboard: Uygulama Planı v2
## Streamlit + Plotly + NetworkX

---

## 1. Vizyon

Orion Dashboard, Sentinel GNN modelinin ürettiği istihbaratı
**görsel, interaktif ve canlı** bir web arayüzüne dönüştürür.

**Hedef Kullanıcı:** Banka fraud analisti  
**Temel Vaat:** "Organize çeteleri tek bakışta gör, detaylarına tıkla, raporla"  
**Dil:** Türkçe

---

## 2. Teknoloji Kararı

### Neden Streamlit?

| Seçenek | Artıları | Eksileri |
|---------|----------|---------|
| Saf HTML/CSS/JS | Taşınabilir | **Statik, ölü ekran**, veri işleme yok |
| Next.js/React | Profesyonel | Bu aşamada overkill |
| **Streamlit** | **Python backend, canlı widget, cache, hızlı prototip** | Tasarım sınırlama (CSS override ile aşılır) |

**Seçim: Streamlit + Plotly (Python) + NetworkX/Plotly Network**

Neden?
- Python-native: Tüm veri işleme sunucu tarafında
- `@st.cache_data`: 15 MB CSV bir kez yüklenir, sonra sadece seçilen küme filtrelenir
- `st.plotly_chart()`: İnteraktif galaksi haritası (zoom, pan, hover, click)
- Canlı widget'lar: Slider, dropdown, multiselect ile gerçek zamanlı filtreleme
- `streamlit run orion.py` — tek komutla çalışır

---

## 3. Veri Kaynakları

| Dosya | Boyut | Yükleme Stratejisi | Dashboard'da Kullanım |
|-------|:-----:|:-------------------:|----------------------|
| `threat_networks.json` | 74 KB | Startup'ta tam yükle | Küme profilleri, KPI |
| `galaxy_map_2d.csv` | 349 KB | Startup'ta tam yükle | UMAP scatter plot |
| `cluster_summary.csv` | 4 KB | Startup'ta tam yükle | Küme özet tablosu |
| `test_predictions.csv` | 15 MB | **`@st.cache_data`** → bellek, istemciye sadece seçilen küme | İşlem detayları |

### Veri Yükleme Stratejisi: "Tamamı Sunucuda, Dilimi İstemcide"

```python
@st.cache_data
def load_predictions():
    """Bir kez yüklenir, bellekte kalır. 15 MB → ~2 sn."""
    return pd.read_csv('data/processed/test_predictions.csv')

# Kullanıcı Küme 23'ü seçtiğinde:
cluster_customers = threat_network['customers']  # [1847, 2931, 412, 3876]
cluster_txns = predictions[predictions['CUSTOMER_ID'].isin(cluster_customers)]
# → Sadece ~200-500 satır istemciye gider (15 MB değil)
```

---

## 4. Sayfa Düzeni

```
┌──────────────────────────────────────────────────────────────┐
│  🔱 ORION — Project Serpico Fraud İstihbarat Paneli          │
│  ─────────────────────────────────────────────────────────── │
│                                                              │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌──────────────┐      │
│  │ 🚨 73   │ │ 🎯 %56  │ │ 💰 1.2M │ │ 🔴 14 / 25   │      │
│  │ Tehdit  │ │Kapsama  │ │ Risk    │ │ Çete         │      │
│  │ Ağı     │ │ Oranı   │ │ Tutarı  │ │ Tespit       │      │
│  └─────────┘ └─────────┘ └─────────┘ └──────────────┘      │
│                                                              │
│  ┌──────── Sidebar (Sol) ────────┐                          │
│  │                               │                          │
│  │  🔍 Filtreler                 │                          │
│  │  ├── Tehdit Tipi [▼ Tümü]     │                          │
│  │  ├── Min Fraud % [━━○━━ 5%]   │                          │
│  │  ├── Min Üye [━━○━━━ 3]       │                          │
│  │  └── Saflık [━━━━○━ %50]      │                          │
│  │                               │                          │
│  │  📋 Tehdit Ağı Listesi        │                          │
│  │  ┌─────────────────────┐      │                          │
│  │  │ 🔴 K38 S5 %15 8üye │ ← tıkla                        │
│  │  │ 🟠 K2  S5 %11 3üye │      │                          │
│  │  │ 🟡 K11 ?? %10 3üye │      │                          │
│  │  │ ...                 │      │                          │
│  │  └─────────────────────┘      │                          │
│  └───────────────────────────────┘                          │
│                                                              │
│  ┌─────────── Ana Panel ──────────────────────────────────┐ │
│  │                                                         │ │
│  │  Tab 1: 🌌 Galaksi Haritası                             │ │
│  │  ┌───────────────────────────────────────────────────┐  │ │
│  │  │  Plotly Scatter — 5.000 müşteri                   │  │ │
│  │  │  Seçilen küme vurgulanır                          │  │ │
│  │  │  Zoom / Pan / Hover / Click                       │  │ │
│  │  └───────────────────────────────────────────────────┘  │ │
│  │                                                         │ │
│  │  Tab 2: 🕸️ Tehdit Ağı Detayı                           │ │
│  │  ┌────────────────────┐ ┌──────────────────────────┐   │ │
│  │  │ KPI Kartları       │ │ Müşteri-Terminal Ağ Grafı│   │ │
│  │  │ Tip: S4 Organize   │ │                          │   │ │
│  │  │ Üye: 4             │ │   M1847 ──┐              │   │ │
│  │  │ Fraud: %9          │ │   M2931 ──┤── T3201     │   │ │
│  │  │ Tutar: 12.450₺     │ │   M0412 ──┤── T3445     │   │ │
│  │  │ Dönem: gün 158-177 │ │   M3876 ──┘              │   │ │
│  │  └────────────────────┘ └──────────────────────────┘   │ │
│  │                                                         │ │
│  │  ┌───────────────────────────────────────────────────┐  │ │
│  │  │ İşlem Tablosu (Sadece bu kümenin müşterileri)     │  │ │
│  │  │ Tarih | Müşteri | Terminal | Tutar | Fraud Prob   │  │ │
│  │  │ ───── | ─────── | ──────── | ───── | ──────────── │  │ │
│  │  │ 158   | 1847    | 3201     | 245₺  | 0.87 🔴     │  │ │
│  │  │ 159   | 2931    | 3445     | 180₺  | 0.72 🟠     │  │ │
│  │  │ ...                                               │  │ │
│  │  └───────────────────────────────────────────────────┘  │ │
│  │                                                         │ │
│  │  Tab 3: 📊 Senaryo Analizi                              │ │
│  │  ┌───────────────────────────────────────────────────┐  │ │
│  │  │ GNN vs XGBoost karşılaştırma bar chart            │  │ │
│  │  │ S1-S5 AUPRC/AUROC                                 │  │ │
│  │  └───────────────────────────────────────────────────┘  │ │
│  └─────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## 5. Bileşen Detayları

### 5.1 KPI Kartları (Üst Bar)

```python
col1, col2, col3, col4 = st.columns(4)
col1.metric("🚨 Tehdit Ağı", len(threat_networks))
col2.metric("🎯 Kapsama", f"%{metrics['coverage']*100:.0f}")
col3.metric("💰 Risk Tutarı", f"₺{total_risk:,.0f}")
col4.metric("🔴 Çete Tespit", f"{metrics['n_detected']} / {metrics['n_real_gangs']}")
```

Custom CSS ile stillendirilecek (glassmorphism efekti).

### 5.2 Sidebar — Filtreler

```python
with st.sidebar:
    st.header("🔍 Filtreler")
    
    threat_type = st.selectbox("Tehdit Tipi", 
        ["Tümü", "S4 Organize Çete", "S5 Kurye Ağı", "Bilinmiyor"])
    
    min_fraud = st.slider("Minimum Fraud Oranı (%)", 0, 50, 5)
    min_members = st.slider("Minimum Üye Sayısı", 2, 20, 3)
    min_purity = st.slider("Minimum Saflık (%)", 0, 100, 0)
```

Filtreler değişince tüm bileşenler **reaktif olarak güncellenir.**

### 5.3 Galaksi Haritası (Tab 1)

```python
import plotly.graph_objects as go

fig = go.Figure()

# Normal müşteriler (gri, küçük)
fig.add_trace(go.Scatter(
    x=normal['umap_x'], y=normal['umap_y'],
    mode='markers',
    marker=dict(size=3, color=normal['suspicion'], 
                colorscale='YlOrRd', opacity=0.3),
    name='Normal Müşteriler'
))

# Seçili küme (büyük, vurgulu)
fig.add_trace(go.Scatter(
    x=selected['umap_x'], y=selected['umap_y'],
    mode='markers',
    marker=dict(size=12, color='#ef4444', 
                line=dict(width=2, color='white')),
    name='Seçili Tehdit Ağı'
))

st.plotly_chart(fig, use_container_width=True)
```

### 5.4 Ağ Grafı (Tab 2 — Mini-graf)

**Seçim: Plotly Network Graph** (kaliteden ödün vermeden)

```python
import networkx as nx

# Kümenin müşteri → terminal bağlantıları
G = nx.Graph()
for cust_id in cluster_customers:
    G.add_node(f"M-{cust_id}", type='customer')
for term_id in cluster_terminals:
    G.add_node(f"T-{term_id}", type='terminal')
for _, row in cluster_txns.iterrows():
    G.add_edge(f"M-{row['CUSTOMER_ID']}", f"T-{row['TERMINAL_ID']}")

# Plotly ile çiz
pos = nx.bipartite_layout(G, customer_nodes)
# → Müşteriler sol, terminaller sağ
# → Kenarlar renkli (fraud_prob'a göre kırmızı/yeşil)
```

Bu yaklaşım tam kontrol sağlar:
- Düğüm boyutu = şüphe skoruna göre
- Kenar rengi = fraud olasılığına göre
- Hover = detay bilgisi
- İnteraktif zoom/pan

### 5.5 İşlem Tablosu (Tab 2 — Alt)

```python
# Sadece seçilen kümenin müşterilerinin test işlemleri
cluster_txns = predictions[predictions['CUSTOMER_ID'].isin(selected_customers)]
cluster_txns = cluster_txns.sort_values('fraud_prob_gnn', ascending=False)

st.dataframe(
    cluster_txns[['TX_TIME_DAYS', 'CUSTOMER_ID', 'TERMINAL_ID', 
                   'TX_AMOUNT', 'TX_FRAUD', 'fraud_prob_gnn']],
    use_container_width=True,
    column_config={
        'fraud_prob_gnn': st.column_config.ProgressColumn(
            "Fraud Olasılığı", min_value=0, max_value=1, format="%.2f"
        ),
        'TX_AMOUNT': st.column_config.NumberColumn(
            "Tutar", format="₺%.2f"
        ),
    }
)
```

### 5.6 Senaryo Analizi (Tab 3)

10. Deney sonuçlarından GNN vs XGBoost karşılaştırması:

```python
# Bar chart: S1-S5 AUPRC karşılaştırma
fig = go.Figure(data=[
    go.Bar(name='XGBoost', x=scenarios, y=xgb_auprc, marker_color='#6b7280'),
    go.Bar(name='GNN (Sentinel)', x=scenarios, y=gnn_auprc, marker_color='#3b82f6'),
])
fig.update_layout(barmode='group', title='Senaryo Bazlı AUPRC')
```

---

## 6. Dosya Yapısı

```
src/orion/
├── orion.py              # Ana Streamlit uygulaması
├── components/
│   ├── __init__.py
│   ├── kpi_cards.py      # KPI kartları bileşeni
│   ├── galaxy_map.py     # Plotly galaksi haritası
│   ├── threat_list.py    # Sidebar tehdit listesi
│   ├── threat_detail.py  # Ağ grafı + detay tablosu
│   └── scenario_chart.py # GNN vs XGBoost karşılaştırma
├── utils/
│   ├── __init__.py
│   ├── data_loader.py    # @st.cache_data ile veri yükleme
│   └── formatters.py     # Sayı/tarih formatlama, renk hesaplama
├── assets/
│   └── style.css         # Custom CSS (glassmorphism, tema)
└── data/ → ../../data/processed/  (symlink veya kopyala)
```

---

## 7. Tasarım Sistemi (CSS Override)

Streamlit'in varsayılan temasını özelleştirmek için `style.css`:

```css
/* Uzay teması — koyu arka plan */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0e1a 0%, #111827 100%);
}

/* Glassmorphism kartlar */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 16px;
}

/* Accent renkler */
:root {
    --accent-danger:  #ef4444;
    --accent-warning: #f59e0b;
    --accent-success: #10b981;
    --accent-primary: #3b82f6;
}
```

Streamlit `.streamlit/config.toml`:
```toml
[theme]
base = "dark"
primaryColor = "#3b82f6"
backgroundColor = "#0a0e1a"
secondaryBackgroundColor = "#111827"
textColor = "#e5e7eb"
font = "sans serif"
```

---

## 8. Uygulama Sırası

| Adım | Dosya | İçerik | Tahmini |
|:----:|-------|--------|:-------:|
| 1 | `utils/data_loader.py` | Cache'li veri yükleme | 10 dk |
| 2 | `orion.py` | Sayfa iskeleti + layout | 15 dk |
| 3 | `assets/style.css` + `config.toml` | Tema + koyu mod | 15 dk |
| 4 | `components/kpi_cards.py` | KPI kartları | 10 dk |
| 5 | `components/galaxy_map.py` | Plotly scatter + tıklama | 25 dk |
| 6 | `components/threat_list.py` | Sidebar liste + filtreler | 15 dk |
| 7 | `components/threat_detail.py` | Ağ grafı + işlem tablosu | 30 dk |
| 8 | `components/scenario_chart.py` | GNN vs XGBoost bar | 10 dk |

**Toplam tahmini:** ~2-2.5 saat

---

## 9. Gereksinimler

```bash
pip install streamlit plotly networkx
```

Çalıştırma:
```bash
cd src/orion
streamlit run orion.py
```

---

## 10. Doğrulama Planı

### Fonksiyonel
- [ ] `streamlit run orion.py` ile hatasız açılır
- [ ] KPI kartları doğru değerleri gösterir
- [ ] Galaksi haritası 5.000 müşteriyi render eder
- [ ] Sidebar filtreler reaktif çalışır
- [ ] Küme seçimi haritayı ve detay panelini günceller
- [ ] Ağ grafı müşteri-terminal ilişkilerini doğru gösterir
- [ ] İşlem tablosu sadece seçilen kümenin verilerini çeker

### Görsel
- [ ] Koyu tema tutarlı ve premium
- [ ] Glassmorphism kartlar render oluyor
- [ ] Plotly grafikleri interaktif (zoom, pan, hover)
- [ ] 1920px ve 1366px ekranlarda düzgün görünüm
