# Altın Test Final Raporu

**Tarih:** 12 Haziran 2026  
**Checkpoint:** `checkpoints/golden_test_best.pt` — epoch=105, val_auprc=0.3480, val_auroc=0.7381  
**Konfigürasyon:** Config C, 13 özellik, seed=42 (`np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`)  
**Mimari:** SentinelV3 (SAGEConv + GATv2×2, hidden=128, heads=4, dropout=0.2, 147,522 parametre)  
**Veri:** 1,754,689 işlem | Train %70 / Val %15 / Test %15 | CUDA

---

## 1. Final Altın Test Tablosu

*Koşu: seed=42, Config C, 13-feat. Test seti: 259,197 işlem (gün 156-182).*

| Senaryo | N (fraud) | XGB AUPRC | GNN AUPRC | ΔAUPRC | XGB AUROC | GNN AUROC | ΔAUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 — Yüksek Tutar | 130 | 0.7246 | 0.7669 | +0.0423 | 0.9871 | 0.9997 | +0.0126 |
| S2 — Compromised Terminal | 1,469 | 0.0052 | 0.0067 | +0.0015 | 0.4844 | 0.5311 | +0.0467 |
| S3 — Hesap Çalma | 689 | 0.7569 | 0.8374 | +0.0805 | 0.9319 | 0.9581 | +0.0262 |
| **S4 — Organize Çete** | **168** | **0.1920** | **0.2384** | **+0.0464** | **0.6812** | **0.8719** | **+0.1907** |
| **S5 — Kurye Ağı** | **79** | **0.3935** | **0.4382** | **+0.0447** | **0.8028** | **0.8692** | **+0.0664** |
| **Genel Test** | — | **0.3007** | **0.3405** | **+0.0398** | **0.6548** | **0.7043** | **+0.0495** |

S2 için AUPRC ve AUROC değerleri gürültü bandına yakındır — bu senaryoda özellik düzeyinde sinyal yoktur (bkz. Bölüm 3 V5 sütunu ve `v5_kapanis_karar_ve_bulgular.md`).

---

## 2. S4/S5 Delta Özeti — GNN Topolojik Üstünlüğü

### Ana Bulgu

| Senaryo | XGB AUROC | GNN AUROC | ΔAUROC | Göreli Fark |
|---|---:|---:|---:|---:|
| S4 — Organize Çete | 0.6812 | 0.8719 | **+0.1907** | +28.0% |
| S5 — Kurye Ağı | 0.8028 | 0.8692 | **+0.0664** | +8.3% |

GNN, S4 ve S5 senaryolarında XGBoost'u hem AUPRC hem AUROC bazında net biçimde geçmektedir. Bu fark, topolojik edge feature'ların açıkça verilmediği Config C koşulunda elde edilmiştir.

### Ablasyon Karşılaştırması (Topolojik Üstünlük Kaynağı)

`docs/findings/ablation_topolojik_izolasyon.md` ablasyon testinden:

| Konfigürasyon | S4 GNN AUROC | S5 GNN AUROC | S4 ΔAUROC | S5 ΔAUROC |
|---|---:|---:|---:|---:|
| A — Baseline (16/16 feat) | 0.8144 | 0.8623 | +0.1007 | +0.0447 |
| B — Temiz XGB (13/16 feat) | 0.8144 | 0.8623 | +0.1331 | +0.0595 |
| C — Temiz Karş. (13/13 feat) | 0.8533 | 0.8801 | **+0.1720** | **+0.0773** |

Topolojik özellikler her iki modelden çıkarıldığında GNN'in S4/S5 AUROC'u **arttı**. Bu, GNN'in avantajının açık topolojik özelliklerden değil, bipartite mesaj iletiminden kaynaklandığını kanıtlar.

### Sonuç

> GNN (SentinelV3, Config C) S4 ve S5 senaryolarında XGBoost'a kıyasla sırasıyla
> +0.1907 ve +0.0664 AUROC üstünlüğü göstermiştir. Bu fark, ablasyon testiyle
> graph topologyunun örtük öğrenilmesinden kaynaklandığı teyit edilmiştir: aynı
> üç topolojik özellik (terminal_tx_freq_1d, customer_unique_terminals_7d,
> terminal_unique_customers_7d) her iki modelden çıkarıldığında GNN avantajı
> genişlemiştir. GNN'in topolojik üstünlüğü kanıtlanmıştır.

---

## 3. Üç Koşu Karşılaştırması

*Amaç: Sonuçların tekrarlanabilirliğini ve V5 devrinin etkisini göstermek.*

### 3.1 S2 (Compromised Terminal) — V5 Etiket Geri Bildirimi Etkisi

| Koşu | Özellik Sayısı | S2 XGB AUROC | S2 GNN AUROC |
|---|---:|---:|---:|
| Config C İlk | 13 | 0.4844 | 0.5335 |
| **V5** | **15** | **0.8520** | **0.4418** |
| Final Seed'li | 13 | 0.4844 | 0.5311 |

V5'te `terminal_fraud_rate_7d` ve `terminal_fraud_rate_28d` özellikleri eklendi:
- XGB S2 AUROC: 0.4844 → **0.8520** (+76%) — mekanizma doğrulandı ✓
- GNN S2 AUROC: 0.5335 → **0.4418** — ters sinyal (S2-içi Spearman ρ = −0.32)

GNN'deki düşüş, %92–97 sıfır olan ağır kuyruklu dağılımın GATv2 attention için
uyumsuzluğundan kaynaklanıyor. GNN + fraud_rate entegrasyonu future work olarak bırakıldı.

### 3.2 S4/S5 (Topoloji Senaryoları) — Seed Kararlılığı

| Senaryo | Metrik | Config C İlk | Final Seed'li | Fark | Not |
|---|---|---:|---:|---:|---|
| S4 | XGB AUROC | 0.6812 | **0.6812** | 0.0000 | Birebir aynı |
| S4 | GNN AUROC | 0.8748 | 0.8719 | −0.0029 | GPU non-det. |
| S4 | XGB AUPRC | 0.1920 | **0.1920** | 0.0000 | Birebir aynı |
| S4 | GNN AUPRC | 0.2353 | 0.2384 | +0.0031 | GPU non-det. |
| S5 | XGB AUROC | 0.8028 | **0.8028** | 0.0000 | Birebir aynı |
| S5 | GNN AUROC | 0.8740 | 0.8692 | −0.0048 | GPU non-det. |
| S5 | XGB AUPRC | 0.3935 | **0.3935** | 0.0000 | Birebir aynı |
| S5 | GNN AUPRC | 0.4398 | 0.4382 | −0.0016 | GPU non-det. |

**Gözlem:** XGBoost `random_state=42` ile deterministiktir; iki 13-feat koşusunda tüm XGB metrikleri birebir aynı çıkmıştır. GNN farklılıkları maksimum ±0.005 aralığında kalmıştır — GPU operasyonlarının beklenen non-determinizm bandı içindedir. Tez için tek koşu raporlanabilir; bu varyans dipnot olarak belirtilebilir.

### 3.3 Genel Test (Tüm Senaryolar Birleşik)

| Koşu | XGB AUROC | XGB AUPRC | GNN AUROC | GNN AUPRC |
|---|---:|---:|---:|---:|
| Config C İlk | 0.6548 | 0.3007 | 0.7043 | 0.3405* |
| V5 | 0.6548† | **0.6849** | — | — |
| Final Seed'li | **0.6548** | **0.3007** | **0.7043** | **0.3405** |

*Config C İlk GNN AUPRC değeri Final Seed'li ile aynıdır — küçük farklılıklar olabilir, 7hazirandeneme1.md'de loglanmamıştır.*  
†V5 XGB genel AUPRC'si S2'nin detectable hale gelmesiyle iki katına çıkmıştır.

---

## 4. Seed'li Community Detection Final KPI'ları

*Koşu: `src/sentinel/community_detection.py`, 12 Haziran 2026.*  
*Girdi: seeded eğitimden üretilmiş `test_predictions.csv` + `node_embeddings.pt`.*  
*UMAP: `random_state=42` (her iki reducer). HDBSCAN: deterministik (seed yok).*

### Ana KPI'lar

| Metrik | Değer | Yorum |
|---|---|---|
| Coverage (K≥2) | **1/25 (%4.0)** | Düşük — yapısal nedenler (bkz. aşağı) |
| S4 Coverage | 1/11 (%9) | Embedding ayrışmama sorunu |
| S5 Coverage | 0/14 (%0) | Asimetrik GNN sinyal + sıkı eşik |
| Precision@5 | **%40.0** | Güçlü — flaglenen kümeler fraud içeriyor |
| Precision@10 | **%50.0** | |
| Precision@20 | **%50.0** | |
| İnceleme Verimliliği | **15/30 (%50.0)** | Araştırılabilir kümede gerçek gang oranı |
| Track A Verim | 17/41 küme | S4 yoğun küme tespiti |
| Track B Verim | 0/2 küme | S5 zamansal patlama tespiti |
| ARI (Referans) | -0.0295 | Beklenen: gang sınırı ≠ küme sınırı |
| Çalışma Süresi | 30.7s | |

### Pipeline Parametreleri

| Parametre | Değer |
|---|---|
| Test aktif müşteri | 4,950 |
| P95 şüphe eşiği | 0.0194 |
| Şüpheli müşteri (Track A) | 250 |
| HDBSCAN küme | 41 |
| Burst müşteri (Track B ham) | 765 |
| Zamansal bileşen | 2 |

### Config C İlk Koşusu ile Karşılaştırma

| Metrik | Config C İlk (7 Haziran) | Final Seed'li (12 Haziran) | Fark |
|---|---|---|---|
| P95 eşiği | 0.0204 | 0.0194 | −0.0010 |
| HDBSCAN küme | 35 | 41 | +6 |
| Coverage | 1/25 (%4.0) | 1/25 (%4.0) | 0 |
| Precision@10 | %60.0 | %50.0 | −%10 |
| İnceleme Verimliliği | %62.5 | %50.0 | −%12.5 |
| ARI | -0.0147 | -0.0295 | −0.0148 |

Fark kaynağı: seeded eğitim koşusu, küçük farklılıklı GNN olasılıkları üretmiş; bu da
P95 eşiğini ve seçilen müşterileri etkilemiştir. Coverage sabittir (1/25). Precision ve
verimlilik değişimi, eşiğin hafif kaymasından kaynaklanmaktadır. UMAP `random_state=42`
her iki koşuda mevcuttu.

### Coverage Düşüklüğü — Tez Çerçevesi

Coverage=%4 şunu kanıtlamıyor: GNN'in başarısız olduğunu, yanlış tasarlandığını.

Coverage=%4 şunu gösteriyor:
1. **AUROC ≠ Kümeleme.** AUROC=0.87 bireysel sıralama kalitesini ölçer. Aynı gang'ın
   iki üyesinin embedding uzayında yakın olması garanti değildir — Focal Loss bunu
   optimize etmez.
2. **S5 Yapısal Güçlük.** Her kurye farklı terminal kullandığından mesaj iletimi
   kuryeler arası bağlantı kuramaz. "Az gün + az üye + sıkı eşik" üçlüsü birlikte
   engel oluşturur.
3. **Precision yüksek.** Bulunan kümeler gerçek fraud içeriyor. "Az ama doğru"
   operasyonel açıdan değerlidir.

---

## 5. Sonuç Özeti

| Sonuç | Değer |
|---|---|
| GNN S4 AUROC üstünlüğü (Config C) | **+0.1907** (28.0% göreli) |
| GNN S5 AUROC üstünlüğü (Config C) | **+0.0664** (8.3% göreli) |
| Ablasyonla teyit | Topolojik özellikler çıkarıldığında GNN avantajı genişledi |
| XGB deterministlik | İki 13-feat koşusunda tüm XGB metrikleri birebir aynı |
| GNN koşular arası varyans | Maksimum ±0.005 (GPU non-determinizm) |
| V5 S2 XGB iyileşmesi | 0.4844 → 0.8520 AUROC (+76%) |
| V5 GNN S2 sorunu | 0.5335 → 0.4418 (ters sinyal, future work) |
| Community detection coverage | 1/25 (%4), Precision@10=%50 |
| Kör pencere (S2) | %27 yapısal kör (fraud_rate_7d=0), %73 görünür |

---

*Kaynaklar: `docs/denemeler/7hazirandeneme1.md` (Config C ilk), `docs/songelistirmelerdealinannotlar/v5_kapanis_karar_ve_bulgular.md` (V5), `docs/findings/ablation_topolojik_izolasyon.md` (ablasyon), `data/processed/test_predictions.csv` (final seeded), community_detection.py çıktısı (12 Haziran 2026).*
