# V5 Geliştirmesi: Gecikmeli Terminal Fraud Oranı (S2 Düzeltmesi)

**Tarih:** 7 Haziran 2026
**Etkilenen dosya:** `src/sentinel/feature_engineering.py`
**Değişiklik:** `ENGINEERED_FEATURES` 13 → 15 özellik
**Durum:** Kod eklendi — doğrulamalar ve yeniden eğitim bekleniyor

---

## 1. Neden gerekti? (S2 sorunu)

Altın Test'te S2 (Compromised Terminal) her iki model için de ölüydü:

| Model | S2 AUPRC | S2 AUROC |
|---|---|---|
| XGBoost | 0.0052 | 0.4844 |
| GNN | 0.0068 | 0.5335 |

AUROC ≈ 0.5, sinyal yokluğunun beklenen davranışıdır (0.4844 gürültü
aralığındadır, bug değildir).

**Kök neden:** S2, Le Borgne simülatöründe yalnızca etiketi değiştirir —
tutar, saat, terminal ve müşteri davranışı tamamen normal kalır. Özellik
düzeyinde S2 fraud'u normal işlemden ayırt edilemez. Projedeki mevcut
`terminal_risk_1d/7d` özellikleri fraud oranı değil **tutar oranı**
ölçüyordu (terminal ort. tutarı / global ortalama); S2'de tutar
değişmediği için bu özellik sinyal üretmiyordu. Koddaki "Senaryo 2'yi
yakalar" yorumu handbook'taki niyetin mirasıydı, implementasyon farklıydı.

---

## 2. Çözüm: Handbook'un standart yaklaşımı

Le Borgne handbook'un S2 için kendi çözümü, **gecikmeli etiket bazlı
terminal risk** özelliğidir (`TERMINAL_ID_RISK_xDAY_WINDOW` mantığı):
işlem t skorlanırken, terminalin `[t − delay − window, t − delay)`
aralığındaki **teyitlenmiş** fraud oranı kullanılır. `delay = 7 gün`,
gerçek hayattaki soruşturma / chargeback gecikmesini modeller.

**Bu temporal leakage değildir.** t anında, t−7 günden eski işlemlerin
fraud sonuçları üretim ortamında gerçekten bilinir. Leakage ancak aynı
günün veya geleceğin etiketi kullanılırsa oluşur.

**Tezde açıkça yazılması gereken varsayım:** tüm fraud'ların işlemden
sonraki 7 gün içinde teyit edildiği varsayılmaktadır.

---

## 3. Eklenen özellikler

| Özellik | Pencere | Açıklama |
|---|---|---|
| `terminal_fraud_rate_7d` | `[t−14g, t−7g)` | Kısa vadeli gecikmeli fraud oranı |
| `terminal_fraud_rate_28d` | `[t−35g, t−7g)` | Uzun vadeli gecikmeli fraud oranı |

Hesaplama: `_compute_terminal_fraud_rates()` — terminal başına kümülatif
fraud toplamı + `searchsorted` ile pencere uçları. Satır döngüsü yok;
10.000 terminal üzerinde numpy vektörel işlem.

**Point-in-time garantisi:** `searchsorted(times, t−7g, side='left')`
yalnızca `t−7g`'den kesinlikle eski işlemleri sayar; mevcut işlem hiçbir
zaman kendi penceresine giremez. Pencere sol-kapalı sağ-açıktır:
`[t−14g, t−7g)`.

---

## 4. Çalıştırma öncesi zorunlu iki doğrulama

1. **`TX_TIME_SECONDS` global mi?** Hesaplama bu sütunu mutlak zaman
   damgası (simülasyon başından itibaren saniye) olarak kullanıyor.
   Özellik listesindeki eski yorum "gün içi işlem zamanı" diyordu —
   sütun gerçekten gün içi (0–86400) ise pencereler sessizce çöp üretir.
   Kontrol: `df.groupby('TX_TIME_DAYS')['TX_TIME_SECONDS'].agg(['min','max'])`
   ilk 5 gün için; max değerleri günler ilerledikçe artmalı.
2. **Index varsayımı:** `_compute_terminal_fraud_rates`, df index'inin
   `0..N−1` RangeIndex olduğunu varsayar (`rate_7d[spos]` konumsal
   yazım). `engineer_edge_features`'a giren df reset_index'li olmalı.

İkisi de doğrulanmadan eğitim başlatılmamalı.

---

## 5. Çalıştırma planı

```
conda activate serpico_main_env
cd C:\Users\atabe\Projects\Project_Serpico
python src/sentinel/train_golden_test.py
python src/sentinel/community_detection.py
```

- **`generate_data.py` TEKRAR ÇALIŞTIRILMAYACAK.** Simülatör seed'li ve
  deterministik (son iki üretimde işlem sayıları birebir aynıydı), ama
  asıl gerekçe: verinin sabit kalması, 13-feat sonuçlarıyla doğrudan
  karşılaştırma yapabilmek için şart.
- Eski checkpoint (13-feat mimari) yine geçersiz olacak; 15-feat
  mimariyle yeni checkpoint üretilecek.
- Beklenen toplam süre: ~50-60 dk.

---

## 6. Sonuçlar nasıl yorumlanacak?

**Beklenti 1 — S2 belirgin iyileşmeli.** Özellikle compromise'ın 8. ve
sonrası günlerindeki işlemler yakalanabilir hale gelir. İlk 7 gün
(delay penceresi) yapısal olarak tespitsiz kalır — bu handbook'ta da
bilinen ve kabul edilen davranıştır; tezde böyle çerçevelenmeli.

**Beklenti 2 — S4/S5'te XGBoost da iyileşebilir.** Gang ve kurye
terminalleri zamanla fraud etiketi biriktirir; gecikmeli oran özelliği
bu sinyali XGBoost'a da taşır. GNN–XGB makası daralabilir.

**Bu daralma tezi zayıflatmaz.** Doğru çerçeve:

> "Etiket geri bildirimi yokken (Config C) GNN'in yapısal üstünlüğü en
> geniştir; gecikmeli etiket geri bildirimi eklendiğinde (V5) tabular
> model kısmen yetişir. GNN'in asıl operasyonel değeri, etiketler henüz
> oluşmadan — kampanyanın erken penceresinde — yapıdan tespit
> edebilmesidir."

Tezde iki ayar olarak sunulabilir: **"etiket geri bildirimi yok"**
(Config C, 13 özellik) ve **"gecikmeli etiket geri bildirimi"**
(V5, 15 özellik). Ablasyon dokümanı (Config A/B/C) geçerliliğini korur.

---

## 7. Ek not: GNN koşular arası varyans

Aynı veri ve aynı 13 özellikle yapılan iki ayrı eğitim, S4 GNN AUROC'u
için 0.8533 ve 0.8748 verdi (Δ ≈ 0.02). Bu fark, rastgele
başlatma/karıştırmadan kaynaklanan normal eğitim varyansıdır.

- Tezde tek koşu raporlanacaksa bu belirsizlik açıkça not edilmeli.
- Vakit kalırsa: 3 farklı seed ile eğitim, ortalama ± std raporlama
  çok daha sağlam olur ve jüriye karşı güçlü bir savunma sağlar.

---

## 8. Kontrol listesi

- [ ] `TX_TIME_SECONDS` global olduğu doğrulandı
- [ ] RangeIndex varsayımı doğrulandı
- [ ] `train_golden_test.py` (15-feat) çalıştırıldı
- [ ] S2 metrikleri önce/sonra karşılaştırıldı
- [ ] S4/S5 delta değişimi not edildi ve çerçevelendi
- [ ] `community_detection.py` yeniden çalıştırıldı
- [ ] Sonuçlar `docs/findings/` altına yeni md olarak eklendi
- [ ] Tez "Limitations" bölümüne 7 günlük delay penceresi varsayımı yazıldı
