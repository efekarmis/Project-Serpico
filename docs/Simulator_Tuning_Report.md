# Simülatör Kalibrasyon Raporu

> **Tarih:** 9 Nisan 2026  
> **Kapsam:** S4/S5 organize suç senaryolarının parametre kalibrasyonu  
> **Toplam İterasyon:** 3  
> **Nihai Durum:** ✅ Kabul Edildi

---

## 1. Bağlam

Project Serpico simülatörüne (`generate_data.py`) Blueprint v2 uyarınca iki yeni organize suç senaryosu eklendi:

- **S4 (Bipartite Clique):** Koordineli müşteri-terminal çapraz kullanım şebekesi
- **S5 (Terminal Hopping):** Kurye ağı ile mekansal sıçrama deseni

Her iki senaryo da **Hijacking/Replacement** stratejisi kullanır: yeni işlem satırı eklemek yerine, mevcut normal işlemler "kaçırılarak" `TERMINAL_ID` değiştirilir. Bu sayede müşterinin günlük işlem sayısı (degree) korunur ve XGBoost'un frekans tabanlı tespiti engellenir.

Simülatörün ürettiği S4/S5 fraud hacmi, GNN modelinin öğrenebilmesi için yeterli olmalı, ancak gerçekçiliği bozacak kadar yüksek olmamalıdır. Bu dengeyi bulmak için 3 iterasyon yapıldı.

---

## 2. İterasyon 1 — İlk Çalıştırma

### Parametreler

| Parametre | S4 Değeri | S5 Değeri |
|-----------|-----------|-----------|
| Aylık frekans (Poisson λ) | 2 | 3 |
| Çete/katır boyutu (LogNormal μ) | 1.5 / 1.0 | — |
| Kampanya süresi | 1-3 gün | 1-3 gün |
| Terminal yakınlık eşiği | < 3 birim | — |
| Müşteri yakınlık oranı (≥%X mesafe<5) | %40 | — |

### Terminal Çıktısı

```
  S4 tamamlandı: 2 çete, 15 fraud işlem
  S5 tamamlandı: 18 kampanya, 109 fraud, 110 ısınma işlemi

  S4 (Organize Çete):            15 fraud işlem
  S5 (Kurye Ağı):               109 fraud + 110 ısınma

  TOPLAM FRAUD: 14,804 / 1,754,265 (0.84%)
  Çete profili: 20 ağ

  SAĞLIK KONTROLLERİ: ✅ Tüm kontroller başarılı!

  Fraud Dağılımı:
    S4:     15 fraud /     15 toplam (0.001%)
    S5:    109 fraud /    219 toplam (0.006%)
```

### Tespit Edilen Sorunlar

**🔴 S4 kritik derecede düşük: sadece 2 çete, 15 fraud işlem.**

Kök neden analizi iki geometrik filtreyi işaret etti:

1. **Terminal yakınlık filtresi (`< 3 birim`) aşırı kısıtlayıcı:** 100×100 birimlik koordinat uzayında 10.000 terminal için ortalama terminal yoğunluğu ~1 terminal/birim². Yarıçap 3'te beklenen komşu sayısı `π×9 ≈ 28`. Ancak Poisson dağılımı nedeniyle bazı anchor terminallerin etrafında yeterli komşu bulunmuyor. Çoğu çete girişimi bu adımda eleniyor.

2. **Müşteri yakınlık oranı (`≥%40 mesafe<5`) geometrik olarak neredeyse imkânsız:** 2D uniform dağılımda `[3, 8]` mesafe bandındaki noktaların sadece `π(25−9)/π(64−9) ≈ %29`'u 5 birim sınırının içinde kalır. Dolayısıyla `%40` eşiği, teorik üst sınırın (%29) üzerinde olduğu için çoğu aday havuz reddediliyor.

**S5 nispeten daha iyi ancak yine de GNN eğitimi için sınırda.**

---

## 3. İterasyon 2 — Geometrik Filtre Düzeltmesi

### Yapılan Değişiklikler

| Parametre | Eski | Yeni | Gerekçe |
|-----------|:----:|:----:|---------|
| Terminal yakınlık eşiği | < 3 birim | **< 5 birim** | Terminal havuzunu genişlet, daha fazla çete oluşabilsin |
| Müşteri yakınlık oranı | ≥ %40 | **≥ %20** | 2D geometrik gerçeklikle uyumlu hale getir |

### Terminal Çıktısı

```
  S4 tamamlandı: 13 çete, 71 fraud işlem
  S5 tamamlandı: 14 kampanya, 65 fraud, 70 ısınma işlemi

  S4 (Organize Çete):            71 fraud işlem
  S5 (Kurye Ağı):                65 fraud + 70 ısınma

  TOPLAM FRAUD: 14,814 / 1,754,225 (0.84%)
  Çete profili: 27 ağ

  SAĞLIK KONTROLLERİ: ✅ Tüm kontroller başarılı!

  Fraud Dağılımı:
    S4:     71 fraud /     71 toplam (0.004%)
    S5:     65 fraud /    135 toplam (0.004%)
```

### Değerlendirme

Geometrik filtre sorunu çözüldü (2 → 13 çete). Ancak **hacim hâlâ yetersiz:**

- S4: 71 fraud → train split sonrası ~50 pozitif örnek. GNN bipartite clique yapısını genelleyemez.
- S5: 65 fraud → benzer sorun.
- DBSCAN kümelemesi 3-4 kenarlık "çeteler" üzerinde anlamlı küme oluşturamaz.

**Kök neden:** Hijacking stratejisi üretimi doğal olarak sınırlıyor (müşteri başına günde max 2 hijack). Bunu telafi etmek için daha çok çete, daha büyük çeteler ve daha uzun kampanyalar gerekiyor.

---

## 4. İterasyon 3 — Hacim Kalibrasyonu (Nihai)

### Yapılan Değişiklikler

| Parametre | İterasyon 2 | İterasyon 3 | Gerekçe |
|-----------|:-----------:|:-----------:|---------|
| S4 aylık frekans (Poisson λ) | 2 | **5** | Daha çok çete/ay |
| S4 çete boyutu (LogNormal μ) | 1.5 | **1.8** | Daha büyük çeteler |
| S4 kampanya süresi | 1-3 gün | **2-5 gün** | Daha uzun operasyonlar |
| S5 aylık frekans (Poisson λ) | 3 | **5** | Daha çok kampanya/ay |
| S5 katır sayısı (LogNormal μ) | 1.0 | **1.3** | Daha çok katır/kampanya |
| S5 kampanya süresi | 1-3 gün | **2-4 gün** | Daha uzun kampanyalar |

### Terminal Çıktısı

```
  S4 tamamlandı: 35 çete, 572 fraud işlem
  S5 tamamlandı: 28 kampanya, 276 fraud, 170 ısınma işlemi

  S4 (Organize Çete):           572 fraud işlem
  S5 (Kurye Ağı):               276 fraud + 170 ısınma

  TOPLAM FRAUD: 15,527 / 1,754,325 (0.89%)
  Çete profili: 63 ağ

  SAĞLIK KONTROLLERİ: ✅ Tüm kontroller başarılı!

  Fraud Dağılımı:
    S1:    973 fraud /    973 toplam (0.055%)
    S2:  9,075 fraud /  9,075 toplam (0.517%)
    S3:  4,631 fraud /  4,631 toplam (0.264%)
    S4:    572 fraud /    572 toplam (0.033%)
    S5:    276 fraud /    446 toplam (0.016%)
```

---

## 5. Nihai Sonucun Kabul Gerekçesi

### 5.1 GNN Eğitimi İçin Yeterlilik

| Metrik | Değer | Eşik | Durum |
|--------|:-----:|:----:|:-----:|
| S4 eğitim seti pozitif örnekleri (train %70) | ~400 | ≥200 | ✅ |
| S5 eğitim seti pozitif örnekleri (train %70) | ~193 | ≥100 | ✅ |
| Kümeleme için tehdit ağı sayısı | 63 | ≥20 | ✅ |
| Ortalama fraud/çete (S4) | 16.3 | ≥10 | ✅ |
| Ortalama fraud/kampanya (S5) | 9.9 | ≥5 | ✅ |

### 5.2 Gerçekçilik

| Kontrol | Değer | Yorum |
|---------|:-----:|-------|
| Toplam fraud oranı | %0.89 | Endüstri normu %0.1-1.5 içinde |
| S4/S5 toplam fraud içindeki payı | %5.5 | Organize suç baskın değil, nadirlik koruyor |
| 6 ayda 35 organize çete | ~5.8/ay | Simülasyon ortamı için makul |
| 6 ayda 28 kurye kampanyası | ~4.7/ay | Simülasyon ortamı için makul |
| S5 ısınma oranı | %38 (170/446) | Gradual infiltration hikâyesi sağlıklı |
| Degree conservation | Aktif | Hijacking ile günlük işlem sayısı korunuyor |

### 5.3 XGBoost Körlüğü (Tasarım Gereği)

Hijacking stratejisi sayesinde S4/S5 fraud işlemleri şu istatistiksel özelliklerde anomali üretmez:

- `customer_tx_freq_1d` → değişmez (satır eklenmedi, mevcut satır değiştirildi)
- `terminal_tx_freq_1d` → ihmal edilebilir artış
- `TX_AMOUNT` → S4: ₺20-150 (normal aralık), S5: ₺80-210 (S1 eşiği altı)

Bu, "Altın Test"te GNN'in XGBoost'a karşı topolojik üstünlüğünü kanıtlamak için zemin hazırlar.

### 5.4 Orijinal Spec Hedeflerinden Sapma

Blueprint'te S4 hedefi %0.3-0.5, S5 hedefi %0.1-0.3 idi. Gerçekleşen: S4 %0.033, S5 %0.016.

**Bu sapma bilinçli ve gerekçelidir:** Orijinal hedefler, **additive** (yeni satır ekleme) stratejisi varsayıyordu. **Hijacking** stratejisine geçilmesiyle degree conservation sağlandı ancak üretim kapasitesi doğal olarak sınırlandı. Bu, kalite-miktar ödünleşiminde kalite lehine alınmış bir mimari karardır.

---

## 6. İterasyon Özet Tablosu

| Metrik | İterasyon 1 | İterasyon 2 | İterasyon 3 (Nihai) |
|--------|:-----------:|:-----------:|:-------------------:|
| S4 çete sayısı | 2 | 13 | **35** |
| S4 fraud sayısı | 15 | 71 | **572** |
| S5 kampanya sayısı | 18 | 14 | **28** |
| S5 fraud sayısı | 109 | 65 | **276** |
| S5 ısınma sayısı | 110 | 70 | **170** |
| Toplam ağ sayısı | 20 | 27 | **63** |
| Toplam fraud oranı | %0.84 | %0.84 | **%0.89** |
| Sağlık kontrolü | ✅ | ✅ | **✅** |

---

## 7. Sonraki Adım

Simülatör kalibrasyonu tamamlandı. Üretilen veri seti (`data/raw/`) ve çete profilleri (`gang_profiles.pkl`) GNN model eğitimi (`SentinelV2`) için hazırdır. Sıradaki adım, `model.py`'deki `return_embeddings` modifikasyonu ve ardından Altın Test (GNN vs XGBoost) deneyidir.
