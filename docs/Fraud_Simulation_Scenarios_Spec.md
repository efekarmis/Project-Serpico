# Fraud Simulation Scenarios — Teknik Spesifikasyon

> **Versiyon:** 2.0 | **Tarih:** 8 Nisan 2026
> **Amaç:** Simülatör kodlaması sırasında doğrudan referans alınacak algoritmik şartname

---

## 1. Veri Şeması ve Metadata Kuralları

### 1.1 Temel Simülasyon Parametreleri

```python
n_customers  = 5000
n_terminals  = 10000
nb_days      = 183        # ~6 ay
start_date   = "2018-04-01"
r            = 5          # Müşteri-terminal normal yarıçapı
```

### 1.2 transactions_df Genişletilmiş Şema

| Sütun | Tip | Kaynak | Açıklama |
|-------|-----|--------|----------|
| `TRANSACTION_ID` | int | Mevcut | Benzersiz işlem ID'si |
| `TX_DATETIME` | datetime | Mevcut | İşlem zaman damgası |
| `CUSTOMER_ID` | int | Mevcut | Müşteri ID'si [0, 4999] |
| `TERMINAL_ID` | int | Mevcut | Terminal ID'si [0, 9999] |
| `TX_AMOUNT` | float | Mevcut | İşlem tutarı |
| `TX_TIME_SECONDS` | int | Mevcut | Epoch başlangıcından saniye |
| `TX_TIME_DAYS` | int | Mevcut | Başlangıçtan gün sayısı |
| `TX_FRAUD` | int | Mevcut | 0=normal, 1=fraud |
| `TX_FRAUD_SCENARIO` | int | Mevcut | 0/1/2/3 + **yeni: 4/5** |
| `GANG_ID` | int | **YENİ** | -1=çete yok, 4001+=S4, 5001+=S5 |

**Etiketleme Konvansiyonları:**

| Durum | TX_FRAUD | TX_FRAUD_SCENARIO | GANG_ID |
|-------|:--------:|:-----------------:|:-------:|
| Normal işlem | 0 | 0 | -1 |
| S1 fraud | 1 | 1 | -1 |
| S2 fraud | 1 | 2 | -1 |
| S3 fraud | 1 | 3 | -1 |
| S4 fraud (çete işlemi) | 1 | 4 | 4001+ |
| S5 fraud (katır sıçraması) | 1 | 5 | 5001+ |
| S5 ısınma (contextual edge) | **0** | **5** | 5001+ |

> **Kritik Kural:** `TX_FRAUD_SCENARIO=5` ve `TX_FRAUD=0` kombinasyonu sadece S5 ısınma işlemlerinde oluşur. Bu, mevcut S1/S2/S3 konvansiyonunun bilinçli bir istisnasıdır.

### 1.3 gang_profiles.pkl Şeması

Simülasyon sonunda ayrı dosya olarak kaydedilecek çete özet tablosu:

```python
gang_profiles = pd.DataFrame({
    'GANG_ID':          int,      # 4001, 4002, ..., 5001, 5002, ...
    'SCENARIO':         int,      # 4 veya 5
    'N_CUSTOMERS':      int,      # Çete/katır üye sayısı
    'N_TERMINALS':      int,      # Kullanılan terminal sayısı
    'CUSTOMER_IDS':     list,     # [23, 45, 167, ...]
    'TERMINAL_IDS':     list,     # [1001, 1003, 1005]
    'START_DAY':        int,      # Kampanya başlangıç günü
    'END_DAY':          int,      # Kampanya bitiş günü
    'N_FRAUD_TX':       int,      # Toplam fraud işlem sayısı
    'TOTAL_AMOUNT':     float,    # Toplam fraud tutarı
    'CENTER_TERMINAL':  int,      # Anchor terminal ID
    'EDGE_DENSITY':     float,    # Bipartite yoğunluk (S4 için)
    'AVG_HOP_DISTANCE': float,    # Ortalama sıçrama mesafesi (S5 için)
})
```

> **Bu dosya model eğitiminde KULLANILMAZ.** Sadece evaluation (ARI hesaplama) ve Orion dashboard tarafından tüketilir.

---

## 2. Senaryo Çakışma ve Yürütme Sırası

### 2.1 Senaryo İzolasyon Kuralı

```
Kural: Bir müşteri S3, S4 ve S5 arasında sadece BİRİNE ait olabilir.
       S1 (tutar bazlı) ve S2 (terminal bazlı) ile çakışma sorun değildir.

Uygulama:
    compromised_pool = set()
    
    # S3 çalışır → compromised müşteriler havuza eklenir
    # S4 çalışır → müşteri seçerken compromised_pool'u atlar, seçtiklerini ekler
    # S5 çalışır → müşteri seçerken compromised_pool'u atlar, seçtiklerini ekler
```

### 2.2 add_frauds() Yürütme Sırası

```python
def add_frauds(customer_profiles_table, terminal_profiles_table, transactions_df):
    # 1. Metadata sütunlarını başlat
    transactions_df['TX_FRAUD'] = 0
    transactions_df['TX_FRAUD_SCENARIO'] = 0
    transactions_df['GANG_ID'] = -1

    # 2. S1: Tutar bazlı etiketleme (sadece label, veri değiştirmez)
    # 3. S2: Compromised terminal (sadece label)
    # 4. S3: Compromised hesap (tutar ×5, compromised_pool'a ekle)
    # 5. S4: Organize çete (hijacking, compromised_pool kontrol)
    # 6. S5: Kurye ağı (hijacking + ısınma, compromised_pool kontrol)

    return transactions_df, gang_profiles
```

---

## 3. Temel Senaryolar (S1, S2, S3)

### 3.1 S1 — Limit Aşımı (High Amount)

```
Kural:      TX_AMOUNT > 220
Etiketleme: TX_FRAUD = 1, TX_FRAUD_SCENARIO = 1
Veri Değ.:  Yok (sadece label atama)
Periyot:    Tüm simülasyon dönemi
```

**Algoritma:**
```python
mask = transactions_df.TX_AMOUNT > 220
transactions_df.loc[mask, 'TX_FRAUD'] = 1
transactions_df.loc[mask, 'TX_FRAUD_SCENARIO'] = 1
```

### 3.2 S2 — Ele Geçirilmiş Terminal (Compromised Terminal)

```
Kural:      Her gün 2 rastgele terminal seçilir, 28 gün boyunca fraud
Etiketleme: TX_FRAUD = 1, TX_FRAUD_SCENARIO = 2
Veri Değ.:  Yok (sadece label atama)
Periyot:    day → day+28
```

**Algoritma:**
```python
for day in range(max_days):
    compromised_terminals = terminal_profiles.TERMINAL_ID.sample(n=2, random_state=day)
    mask = (df.TX_TIME_DAYS >= day) & \
           (df.TX_TIME_DAYS < day + 28) & \
           (df.TERMINAL_ID.isin(compromised_terminals))
    transactions_df.loc[mask, 'TX_FRAUD'] = 1
    transactions_df.loc[mask, 'TX_FRAUD_SCENARIO'] = 2
```

### 3.3 S3 — Ele Geçirilmiş Hesap (Account Takeover)

```
Kural:      Her gün 3 rastgele müşteri seçilir, 14 gün boyunca
            İşlemlerin 1/3'ü fraud: tutar ×5 ile çarpılır
Etiketleme: TX_FRAUD = 1, TX_FRAUD_SCENARIO = 3
Veri Değ.:  TX_AMOUNT *= 5 (seçilen 1/3 işlemler için)
Periyot:    day → day+14
```

**Algoritma:**
```python
for day in range(max_days):
    compromised_customers = customer_profiles.CUSTOMER_ID.sample(n=3, random_state=day)
    compromised_pool.update(compromised_customers.values)  # S4/S5 izolasyonu için
    
    mask = (df.TX_TIME_DAYS >= day) & \
           (df.TX_TIME_DAYS < day + 14) & \
           (df.CUSTOMER_ID.isin(compromised_customers))
    
    fraud_indices = random.sample(list(mask_indices), k=len(mask_indices)//3)
    transactions_df.loc[fraud_indices, 'TX_AMOUNT'] *= 5
    transactions_df.loc[fraud_indices, 'TX_FRAUD'] = 1
    transactions_df.loc[fraud_indices, 'TX_FRAUD_SCENARIO'] = 3
```

---

## 4. Senaryo 4 — Organize Çete (Bipartite Clique)

### 4.1 Konsept

Bir grup müşteri, fiziksel olarak yakın bir grup terminalde koordineli çapraz işlem yapar. Bireysel işlemler istatistiksel olarak normal görünür; anomali **sadece** topolojik yapıdadır (bipartite yoğunluk).

### 4.2 Parametre Tablosu

| Parametre | Değer | Dağılım | Gerekçe |
|-----------|-------|---------|---------|
| Aylık çete sayısı | 0-5 | `Poisson(λ=2)` | Stokastik frekans |
| Çete boyutu (müşteri) | 3-12 | `max(3, int(LogNormal(μ=1.5, σ=0.5)))` | Sağa çarpık |
| Terminal sayısı | 2-5 | `max(2, int(LogNormal(μ=0.7, σ=0.4)))` | Küçük kümeler |
| Kampanya süresi | 1-3 gün | `Uniform` | Kısa patlama |
| Üye katılım oranı | %70-100 | `Uniform` | Absenteeism |
| Kenar kullanım oranı | %50-80 | `Uniform` | Fuzzy clique |
| Tutar aralığı | ₺20-150 | `Uniform` | Micro-structuring |

### 4.3 Terminal Havuzu Seçimi

```
Adım 1: Rastgele bir "Anchor Terminal" (T₀) seç
Adım 2: T₀'a en yakın 1-4 terminali çete terminali olarak seç
         Koşul: mesafe(T₀, Tᵢ) < 3 birim
         Gerekçe: Aynı sokaktaki işbirlikçi dükkânlar
```

### 4.4 Müşteri Seçimi (Adjacent Region Stratejisi)

```
Adım 1: Anchor terminal T₀'dan mesafesi 3-8 birim olan müşterileri bul
         Koşul: 3 ≤ mesafe(Cⱼ, T₀) ≤ 8
         
Adım 2: Bu havuzdan LogNormal dağılımla n_customers kadar seç
         Koşul: Seçilen müşteri compromised_pool'da OLMAMALI
         
Adım 3: Minimum %40'ının T₀'a mesafesi < 5 olduğunu doğrula
         Gerekçe: Bu müşterilerin available_terminals'inde T₀ zaten var
                  → kenar "normal" görünür, XGBoost kör kalır
         
         Kalan ~%60'ı: mesafesi 5-8 → T₀ available listesinde yok
                        → küçük sınır ihlali, S5'ten çok farklı
```

**Neden bu mesafe aralığı ?**
- `< 3 birim` → müşteriler zaten bu terminallerin doğal müşterisi → anomali yok
- `3-8 birim` → r=5 sınırını kucaklar → kısmen normal, kısmen sınır ihlali ✅
- `> 15 birim` → S5'e (terminal hopping) dönüşür → senaryolar karışır

### 4.5 Hijacking Algoritması

```
HER ÇETENİN HER AKTİF GÜNÜ İÇİN:
    1. Katılacak üyeleri belirle (katılım oranı %70-100)
    
    2. Her katılımcı müşteri için:
        a. O müşterinin O GÜNDEKİ normal işlemlerini bul
        b. İşlem yoksa → bu müşteri bu gün atlanır (degree=0 korunur)
        c. İşlem varsa → en fazla 1-2 tanesini hijack et
           (kısıt: müşterinin günlük toplam işlem sayısı değişmemeli)
        
    3. Hijack edilecek işlem seçimi:
        a. Müşterinin o günkü işlemlerinden rastgele 1 VEYA 2 seç
           Kısıt: hijack sayısı ≤ toplam_günlük_işlem_sayısı × 0.5
        b. İşlemin orijinal TERMINAL_ID'sini → çete terminaliyle değiştir
           Hangi çete terminali? Fuzzy clique kuralına göre:
           Müşteri, çete terminallerinin %50-80'lik rastgele alt kümesinden seçer
        c. TX_AMOUNT'a gürültü ekle:
           yeni_tutar = Uniform(20, 150)  # Müşteri profili kullanılmıyor
        d. TX_FRAUD = 1
        e. TX_FRAUD_SCENARIO = 4
        f. GANG_ID = bu çetenin ID'si (4001, 4002, ...)
        
    4. Hijack EDİLMEYEN normal işlemler aynen kalır:
        TX_FRAUD = 0, TX_FRAUD_SCENARIO = 0, GANG_ID = -1
```

### 4.6 S4 Doğrulama Kısıtları

Simülasyon sonrası şu kontroller yapılmalıdır:

```python
# 1. Degree Conservation — EN KRİTİK
for customer in gang_customers:
    fraud_day_degree  = tx_count(customer, fraud_day)
    normal_day_degree = mean(tx_count(customer, normal_days))
    assert abs(fraud_day_degree - normal_day_degree) <= 2 * std_degree

# 2. Tutar normalliği
assert all(gang_amounts < 220)   # S1 ile çakışma yok
assert all(gang_amounts > 10)    # Mantıksız küçük tutar yok

# 3. Müşteri izolasyonu
assert gang_customer_ids.isdisjoint(compromised_pool_s3)

# 4. Toplam fraud oranı
s4_fraud_ratio = n_s4_frauds / total_transactions
assert 0.003 <= s4_fraud_ratio <= 0.005  # %0.3 - %0.5
```

---

## 5. Senaryo 5 — Kurye Ağı (Terminal Hopping)

### 5.1 Konsept

"Katır" müşteriler, kendi coğrafi yarıçaplarının çok dışındaki terminallerde koordineli işlem yapar. Mekansal sıçrama deseni oluşturur. Kampanya öncesinde "ısınma" işlemleriyle komşuluk kümesi kademeli olarak genişletilir.

### 5.2 Parametre Tablosu

| Parametre | Değer | Dağılım | Gerekçe |
|-----------|-------|---------|---------|
| Aylık kampanya sayısı | 1-5 | `Poisson(λ=3)` | Stokastik |
| Kampanya başına katır | 2-6 | `max(2, int(LogNormal(μ=1.0, σ=0.4)))` | Sağa çarpık |
| Kampanya süresi | 1-3 gün | `Uniform` | Çok günlü |
| Sıçrama mesafesi | Kişiye özgü | `r × Uniform(3, 8)` yani `Uniform(15, 40)` | Stokastik eşik |
| Temporal jitter | 1-8 saat | `Uniform(3600, 28800)` saniye | Yığılma önlemi |
| Tutar aralığı | ₺80-210 | `Uniform` | S1 altında, orta-yüksek |
| Katır tekrar kullanımı | %30 | `Bernoulli(0.3)` | Bazı katırlar tekrar seçilir |
| Ön ısınma süresi | 2-5 gün önceden | — | Gradual infiltration |

### 5.3 Katır Seçimi

```
Adım 1: Havuz = tüm müşteriler - compromised_pool
Adım 2: LogNormal dağılımla n_mules kadar seç
Adım 3: Tekrar kullanım: önceki kampanyaların katırlarından %30'unu
         yeniden seç (ama farklı terminallerde)
```

### 5.4 Hedef Terminal Seçimi

```
Her katır müşteri Cⱼ için:
    1. Customer-specific hop distance hesapla:
       hop_dist = r × Uniform(3, 8)  # Kişiye özgü, 15-40 birim arası
       
    2. Müşteriden hop_dist ± %20 uzaklıktaki terminalleri bul:
       candidates = terminaller WHERE
           mesafe(Cⱼ, Tₖ) ∈ [hop_dist × 0.8, hop_dist × 1.2]
       
    3. candidates'ten kampanya terminali seç (1-3 terminal)
```

### 5.5 Gradual Infiltration (Ön Isınma) Algoritması

```
Kampanya Gün 0'dan ÖNCE:

    Gün -(3-5):  # Rastgele 3-5 gün öncesi
        mesafe_band = [r+5, r+15]  yani [10, 20] birim
        Katır, bu mesafe bandındaki rastgele 1 terminalde
        1 küçük işlem yapar (₺5-25)
        
        Etiketleme:
            TX_FRAUD = 0          # Yasal işlem
            TX_FRAUD_SCENARIO = 5 # Çetenin ayak izi (contextual edge)
            GANG_ID = 5001+       # Çete bağlamı
        
        Uygulama: Hijacking DEĞİL, yeni satır ekleme
        (Isınma işlemi müşterinin o günkü normal trafik paternine ek olarak oluşur.
         Bu, degree'yi biraz artırır — kasıtlı. Ama 1 işlem → ihmal edilebilir.)

    Gün -(1-2):
        mesafe_band = [r+15, r+25]  yani [20, 30] birim
        Aynı mantık, 1 küçük işlem (₺10-30)
        Aynı etiketleme kuralları

KAMPANYA GÜNLERİ (Gün 0, 1, ... N):
    Gerçek fraud işlemleri — aşağıdaki hijacking algoritması uygulanır
```

### 5.6 S5 Hijacking Algoritması

```
HER KAMPANYANIN HER AKTİF GÜNÜ İÇİN:
    1. Her katır müşteri için:
        a. O müşterinin O GÜNDEKİ normal işlemlerini bul
        b. İşlem yoksa → atla
        c. İşlem varsa → 1-2 tanesini hijack et
           Kısıt: hijack sayısı ≤ toplam × 0.5
           
    2. Hijack detayları:
        a. TERMINAL_ID → hedef terminal (hop_dist uzaktaki)
        b. TX_AMOUNT = Uniform(80, 210)
        c. TX_TIME_SECONDS'a temporal jitter ekle:
           orijinal_zaman += Uniform(3600, 28800)  # 1-8 saat kaydır
           Kısıt: 0 < yeni_zaman < 86400 (gün sınırını aşmasın)
        d. TX_FRAUD = 1
        e. TX_FRAUD_SCENARIO = 5
        f. GANG_ID = bu kampanyanın ID'si (5001, 5002, ...)
```

### 5.7 S5 Doğrulama Kısıtları

```python
# 1. Mesafe doğrulaması
for tx in s5_fraud_transactions:
    customer_loc = (x_customer, y_customer)
    terminal_loc = (x_terminal, y_terminal)
    actual_dist  = euclidean(customer_loc, terminal_loc)
    assert actual_dist > r * 2.5   # En az 12.5 birim (çok yakın olmamalı)

# 2. Isınma işlemleri doğru etiketlenmiş
warmup_txs = df[(df.TX_FRAUD_SCENARIO == 5) & (df.TX_FRAUD == 0)]
assert len(warmup_txs) > 0

# 3. Müşteri izolasyonu
assert mule_ids.isdisjoint(compromised_pool_s3)
assert mule_ids.isdisjoint(gang_customer_ids_s4)

# 4. Toplam fraud oranı
s5_fraud_ratio = n_s5_frauds / total_transactions
assert 0.001 <= s5_fraud_ratio <= 0.003  # %0.1 - %0.3
```

---

## 6. Çıktı Dosya Yapısı

```
data/raw/
├── 2018-04-01.pkl      # Günlük işlemler (mevcut + S4/S5 hijacked)
├── 2018-04-02.pkl
├── ...
├── 2018-09-30.pkl
└── gang_profiles.pkl   # YENİ: Çete profil tablosu
```

Her günlük `.pkl` dosyası, o güne ait tüm işlemleri içerir. S4/S5 hijacking sonucu değişen satırlar bu dosyalara zaten yansımış olur (in-place modification).

---

## 7. Simülasyon Sonrası Sağlık Kontrolleri

Simülasyon tamamlandıktan sonra çalıştırılacak doğrulama kontrolleri:

```python
# ═══ GENEL KONTROLLER ═══
assert 'GANG_ID' in transactions_df.columns
assert transactions_df.GANG_ID.isna().sum() == 0

# ═══ ETIKET TUTARLILIĞI ═══
# TX_FRAUD=0 olan satırlarda TX_FRAUD_SCENARIO sadece 0 veya 5 olabilir
non_fraud = transactions_df[transactions_df.TX_FRAUD == 0]
assert set(non_fraud.TX_FRAUD_SCENARIO.unique()).issubset({0, 5})

# TX_FRAUD=1 olan satırlarda TX_FRAUD_SCENARIO 1-5 arası olmalı
fraud = transactions_df[transactions_df.TX_FRAUD == 1]
assert fraud.TX_FRAUD_SCENARIO.isin([1,2,3,4,5]).all()

# ═══ SENARYO İZOLASYONU ═══
s3_customers = set(transactions_df[transactions_df.TX_FRAUD_SCENARIO==3].CUSTOMER_ID)
s4_customers = set(transactions_df[transactions_df.TX_FRAUD_SCENARIO==4].CUSTOMER_ID)
s5_customers = set(transactions_df[transactions_df.TX_FRAUD_SCENARIO==5].CUSTOMER_ID)
assert s3_customers.isdisjoint(s4_customers)
assert s3_customers.isdisjoint(s5_customers)
assert s4_customers.isdisjoint(s5_customers)

# ═══ DEGREE CONSERVATION (S4) ═══
# S4 fraud günlerinde müşteri başına işlem sayısı normal aralıkta mı?
for gang_id in gang_profiles[gang_profiles.SCENARIO==4].GANG_ID:
    gang_txs = transactions_df[transactions_df.GANG_ID == gang_id]
    # ... istatistiksel karşılaştırma ...

# ═══ FRAUD ORAN KONTROLLERİ ═══
total = len(transactions_df)
print(f"S1: {(transactions_df.TX_FRAUD_SCENARIO==1).sum()/total*100:.2f}%")
print(f"S2: {(transactions_df.TX_FRAUD_SCENARIO==2).sum()/total*100:.2f}%")
print(f"S3: {(transactions_df.TX_FRAUD_SCENARIO==3).sum()/total*100:.2f}%")
print(f"S4: {(transactions_df.TX_FRAUD_SCENARIO==4).sum()/total*100:.2f}%")
print(f"S5 fraud: {((transactions_df.TX_FRAUD_SCENARIO==5)&(transactions_df.TX_FRAUD==1)).sum()/total*100:.2f}%")
print(f"S5 warmup: {((transactions_df.TX_FRAUD_SCENARIO==5)&(transactions_df.TX_FRAUD==0)).sum()/total*100:.2f}%")

# ═══ gang_profiles.pkl DOĞRULAMASI ═══
assert os.path.exists('../data/raw/gang_profiles.pkl')
gp = pd.read_pickle('../data/raw/gang_profiles.pkl')
assert set(gp.columns) >= {'GANG_ID','SCENARIO','CUSTOMER_IDS','TERMINAL_IDS',
                            'START_DAY','END_DAY','N_FRAUD_TX'}
```
