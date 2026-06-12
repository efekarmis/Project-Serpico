# V5 Kapanış: Gecikmeli Fraud Oranı — Bulgular ve Karar

**Tarih:** 8 Haziran 2026
**Durum:** KAPANDI — karar verildi
**İlgili doküman:** `v5_terminal_fraud_rate_notlari.md` (açılış notları)

---

## 1. Deneyin Amacı (Özet)

S2 (Compromised Terminal) her iki modelde de ölüydü (AUROC ≈ 0.5), çünkü S2
yalnızca etiketi değiştirir — özellik düzeyinde sinyal yoktur. Le Borgne
handbook'un standart çözümü olan gecikmeli etiket bazlı terminal fraud oranı
(`delay = 7 gün`) iki özellik olarak eklendi: `terminal_fraud_rate_7d`
(`[t−14g, t−7g)`) ve `terminal_fraud_rate_28d` (`[t−35g, t−7g)`).

---

## 2. Bulgular

### 2.1 XGBoost — Mekanizma kanıtlandı ✅

| Metrik | 13-feat (önce) | 15-feat (sonra) |
|---|---|---|
| S2 AUROC | 0.4844 | **0.8520** |
| S2 AUPRC | 0.0052 | **0.6325** |
| Genel test AUPRC | 0.3007 | **0.6849** |

S2-içi Spearman ρ(XGB skoru, fraud_rate_7d) = **+0.84** — özellik doğru
yönde, güçlü kullanılıyor.

### 2.2 GNN — Ters sinyal 🚨

| Metrik | 13-feat | 15-feat |
|---|---|---|
| S2 AUROC | 0.5335 | **0.4418** (rastgele altı) |

S2-içi Spearman ρ(GNN skoru, fraud_rate_7d) = **−0.32** — model aynı
özelliği ters yönde kullanıyor. Bu genelleme sorunu değil, modelin özelliği
sindirememesi.

### 2.3 Kör pencere gerçeği (merge doğrulamasıyla)

Test S2 fraud'larının **%73.1'inde sinyal mevcut** (fraud_rate_7d > 0),
%26.9'u yapısal kör pencerede. İlk teşhisteki "%97 kör" sayısı diag
scriptindeki `build_streak_starts` bugundan kaynaklanıyordu — **tezde
kullanılacak doğru sayı %27 kör / %73 görünür.** Kör pencere, delay=7
varsayımının kaçınılmaz maliyetidir ve handbook'ta da bilinen davranıştır.

### 2.4 Mekanik şüpheli: ağır kuyruklu dağılım

| Özellik | Train sıfır oranı | Train std | Test max z-score |
|---|---|---|---|
| terminal_fraud_rate_7d | %97.2 | 0.0707 | **14.0** |
| terminal_fraud_rate_28d | %91.6 | 0.0562 | **17.7** |

Neredeyse-binary, ağır kuyruklu bu dağılım StandardScaler sonrası uç
z-skorları üretiyor. Ağaç modeller (XGBoost) bundan etkilenmez; GATv2
attention + MLP için saturasyon/dengesizlik riski gerçektir. İnversiyonun
(ρ=−0.32) tam mekanizması teşhis edilemedi — koşunun checkpoint'i
kaydedilmemişti (bu eksik artık giderildi).

---

## 3. Karar

**V5, "gecikmeli etiket geri bildirimi" deneyi olarak XGBoost sonucuyla
raporlanacak. GNN karşılaştırma ekseni Config C'de (13 özellik) kalacak.
GNN + fraud-rate entegrasyonu future work.**

Gerekçe:

1. Tezin çekirdek iddiası (GNN'in topolojik üstünlüğü) Config C ablasyonu
   ve Altın Test ile zaten temiz biçimde kanıtlandı.
2. V5'in amacı "S2 etiket geri bildirimiyle çözülür" göstermekti —
   XGBoost 0.485 → 0.852 bunu tek başına kanıtlıyor.
3. Ağır kuyruklu özelliğin GNN'e entegrasyonu ayrı bir mühendislik
   problemi; teslim takvimi içinde çözüm garantisi yok.

---

## 4. Tez İçin Çerçeve Paragrafları

**Etiket geri bildirimi bulgusu:**

> "Gecikmeli etiket bazlı terminal fraud oranı eklendiğinde tabular model
> S2 senaryosunda 0.48'den 0.85 AUROC'a yükselmiştir. Bu, S2'nin özellik
> düzeyinde ayırt edilemezliğinin etiket geri bildirimi varsayımıyla
> aşılabildiğini gösterir. Geri bildirim gecikmesi (7 gün) nedeniyle her
> compromise'ın ilk haftası yapısal olarak tespitsiz kalır; test
> kümesindeki S2 vakalarının %27'si bu kör penceredeydi."

**GNN entegrasyon sınırlaması (Limitations / Future Work):**

> "Aynı özellikler GNN'e kenar özelliği olarak verildiğinde model sinyali
> ters yönde kullanmıştır (S2-içi Spearman ρ = −0.32). Eğitim kümesinde
> %92–97 oranında sıfır olan ve standartlaştırma sonrası 14–18 z-skoruna
> ulaşan bu ağır kuyruklu dağılımın, attention tabanlı mimarilere
> entegrasyonu dağılım-duyarlı ön işleme (log dönüşümü, kırpma veya
> kuantil normalizasyon) gerektirmektedir ve gelecek çalışma olarak
> bırakılmıştır. Bu bulgu, ağaç tabanlı modellerin heterojen ölçekli
> özelliklere karşı doğal dayanıklılığı ile sinir ağlarının ön işleme
> hassasiyeti arasındaki bilinen farkın somut bir örneğidir."

**Operasyonel anlatı (Tartışma):**

> "Etiket geri bildirimi mevcut olduğunda tabular model S2'de GNN'e
> yetişmekte ve geçmektedir; GNN'in operasyonel değeri, etiketlerin henüz
> oluşmadığı erken pencerede — organize kampanyaların ilk günlerinde —
> graf yapısından tespit yapabilmesidir (S4/S5 sonuçları, Config C)."

---

## 5. Bu Süreçte Yapılan Altyapı Düzeltmeleri

1. **Checkpoint kaydı eklendi** — `train_golden_test.py` artık en iyi
   modeli `checkpoints/golden_test_best.pt` olarak kaydediyor; içine
   **özellik isim listesi** (sadece boyut değil), epoch, val metrikleri ve
   tüm config gömülüyor. Bu eksiğin maliyeti bu süreçte görüldü: bayat bir
   checkpoint (eski SentinelV2, 14-feat) yanlış teşhise yol açtı.
2. **Bayat checkpoint arşivlendi** —
   `checkpoints/archive/sentinel_v3_best_SentinelV2_14feat_ep23.pt`
3. **CSV zenginleştirildi** — `test_predictions.csv` artık
   `terminal_fraud_rate_7d/28d` sütunlarını içeriyor; gelecekteki
   teşhisler yeniden hesaplama/merge olmadan yapılabilecek.
4. **Seed sabitleme** — final koşu öncesi `np.random.seed(42)`,
   `torch.manual_seed(42)`, `torch.cuda.manual_seed_all(42)` ve XGBoost
   `random_state=42` ekleniyor (tekrarlanabilirlik).

---

## 6. Future Work: GNN Entegrasyonu Denenecekse (Seçenek 2 Spesifikasyonu)

Bir saat ayrılabilirse denenebilecek tek-koşuluk deney:

1. İki fraud_rate özelliğine StandardScaler yerine: `np.log1p(rate × 100)`
   sonrası ölçekleme **veya** z-skorlarını ±5'e kırpma **veya**
   `QuantileTransformer(output_distribution='normal')`.
2. Alternatif mimari hamle: bu iki özelliği GATv2 attention'a (edge_attr)
   sokmadan yalnızca son MLP sınıflandırıcıya vermek.
3. Başarı ölçütü: GNN S2 AUROC > 0.75 ve S2-içi ρ > +0.5; S4/S5
   AUROC'larında Config C'ye göre ≥ −0.02'den fazla gerileme olmaması.

Garanti yok — inversiyon mekanizması tam çözülmedi. Çıkmazsa Seçenek 1
çerçevesi geçerli kalır.

---

## 7. Final Koşu Planı (Config C)

```
conda activate serpico_main_env
cd C:\Users\atabe\Projects\Project_Serpico
python src/sentinel/train_golden_test.py
python src/sentinel/community_detection.py
```

- ENGINEERED_FEATURES = 13 (V5 özellikleri yorum satırında, hesaplama korunuyor)
- Seed = 42, checkpoint kaydı aktif
- Bu koşunun çıktıları tezin **final** sayılarıdır
- `community_detection_analiz.md` bu koşunun sayılarıyla tazelenecek
- Tezde tek-koşu varyansı (gözlenen ±0.02 AUROC) not edilecek

### Kontrol listesi

- [ ] Feature listesi 13'e döndürüldü, seed eklendi
- [ ] Final train_golden_test.py koşusu tamamlandı
- [ ] golden_test_best.pt oluştu ve feature_names doğru
- [ ] community_detection.py final çıktıları üretildi
- [ ] Altın Test ve community detection dokümanları final sayılarla güncellendi
- [ ] V5 bulguları tezin Bulgular + Limitations bölümlerine işlendi
