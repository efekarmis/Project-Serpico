# Project Serpico — İstihbarat Katmanı: Kavramsal Açıklama
## "GNN Ne Öğrendi? UMAP Ne Gösteriyor? Kümeler Ne İfade Ediyor?"

---

## 1. GNN Ne Öğretti Bize?

Model eğitimi boyunca SentinelV3'e şunu sorduk:

> "Bu iki düğüm (müşteri ve terminal) arasındaki işlem fraud mu değil mi?"

Model bunu öğrenebilmek için her düğümü **128 sayıdan oluşan bir vektöre**
dönüştürmeyi öğrendi. Bu vektöre **embedding** (gömme) diyoruz.

```
Müşteri 1847  →  [0.23, -0.84, 0.12, 0.67, ... ]  (128 sayı)
Müşteri 2931  →  [0.21, -0.81, 0.14, 0.65, ... ]  (128 sayı)
Müşteri 9999  →  [-0.55, 0.33, -0.71, 0.02, ... ] (128 sayı)
```

Buradaki kritik soru şu: **Bu 128 sayı ne anlam taşıyor?**

### Embedding = Davranışsal Parmak İzi

GNN'in mesaj iletim mekanizması sayesinde her müşterinin embedding'i
şu bilgileri kodluyor:

- Hangi terminallere ne sıklıkla gittiği
- İşlem tutarlarının normal müşterilere göre sapması
- Komşu terminallerin risk profili
- Komşu müşterilerin davranış kalıpları (1-hop, 2-hop)

> **Kritik Nokta:** İki müşterinin embedding'leri birbirine yakınsa,
> bu iki müşteri **benzer davranış kalıplarına sahip** demektir.
> Kimler benzer davranır? Aynı çetenin üyeleri.

---

## 2. UMAP: "128 Boyutlu Uzayı Görmek"

### Sorun

128 boyutlu bir uzayı doğrudan görmek imkansız. Haritaya çizemeyiz,
ekrana yansıtamayız.

### Çözüm: UMAP (Uniform Manifold Approximation and Projection)

UMAP, yüksek boyutlu uzaydaki **yerel yapıyı koruyarak** boyut indirger.

```
128 boyut  ──UMAP──→  2 boyut  (ekranda göstermek için)
128 boyut  ──UMAP──→  10 boyut (daha doğru kümeleme için)
```

### "Yakınlık" Ne Anlama Geliyor?

Evet, haritadaki **mesafe gerçek bir anlam taşıyor:**

```
Haritada yakın iki nokta
        ↓
128 boyutlu uzayda da yakın
        ↓
Benzer davranış kalıpları
        ↓
Muhtemelen benzer risk profili
```

```
Haritada uzak iki nokta
        ↓
Tamamen farklı davranış kalıpları
        ↓
Farklı risk kategorisi
```

### Galaksi Haritasındaki Yapılar

```
                    Harita Anatomisi
    ┌────────────────────────────────────────────┐
    │                                            │
    │   🔴 Kırmızı kenar    Normal merkezden    │
    │   noktalar             uzaklaşmış fraud    │
    │                        müşteriler          │
    │                                            │
    │   ⚫ Gri bulut         "Normal" müşteriler │
    │   (merkez)             benzer alışveriş    │
    │                        alışkanlıkları      │
    │                                            │
    │   🔵🟡🟢 Renkli       HDBSCAN'ın          │
    │   kümeler              organize hareket    │
    │                        tespit ettiği gruplar│
    └────────────────────────────────────────────┘
```

### v1 vs v2: Bipartite Graf Sorunu

İlk denemede tüm 15.000 düğümü (5.000 müşteri + 10.000 terminal)
aynı UMAP'a verdik. Sonuç:

```
v1 Sonucu:                    v2 Sonucu:
                              
Sol galaksi  |  Sağ galaksi   Tek tutarlı harita
(müşteriler) | (terminaller)  
                              Çünkü: Müşteriler ayrı
❌ Çeteler ikiye bölünüyor    kümeland → ortak terminaller
❌ S4 kümeleri parçalanıyor   1-hop ile sonradan ekleniyor
```

**Neden ikiye bölünüyordu?** Node feature'larımızın 5. boyutu
`node_type` (0=müşteri, 1=terminal). GNN bu iki tipi doğal olarak
ayrı uzaylarda öğreniyor — bu doğru bir mimari karar. Ama
görselleştirme için "aynı galaksi" istiyorsak müşteri ve terminalleri
ayrı işlemeliyiz.

---

## 3. Community Detection Pipeline: Adım Adım

### Büyük Resim

```
GNN Embeddings (128d)
        │
        ▼
   [Sadece Müşteriler]
   5.000 × 128d
        │
        ▼
   UMAP (128d → 10d)     ←── Kümeleme için boyut indirgeme
        │                     (Boyutluluk Laneti önlemi)
        ▼
   Şüpheli Müşteriler    ←── P90 eşiği üstü şüphe skoru
   (~500 müşteri)              (sadece test seti, leakage yok)
        │
        ▼
   HDBSCAN Kümeleme      ←── "Bu 500 içinde organize gruplar var mı?"
   ~73 küme bulundu
        │
        ▼
   1-Hop Terminal Analizi ←── Her kümenin ortak terminalleri
   "Hangi terminali         bulunuyor → S4 mi S5 mi?
    birlikte kullandılar?"
        │
        ▼
   Tehdit Ağı Profilleri  ←── JSON çıktısı → Orion Dashboard
```

### Neden HDBSCAN? (DBSCAN değil)

DBSCAN tek bir "yarıçap" (epsilon) parametresi kullanır.
S4 çeteleri küçük ve sıkı (3-8 kişi), S5 kampanyaları
büyük ve dağınık (10-30 kişi). Tek epsilon her ikisini de bulamaz.

```
DBSCAN: "Yarıçap 0.5 içinde en az 3 komşu varsa küme"
         → Küçük çeteleri bulur AMA büyük kampanyaları kaçırır
         → Büyük kampanyaları bulur AMA küçük çeteleri gürültü sayar

HDBSCAN: Hiyerarşik yoğunluk → Otomatik olarak her yoğunluk
          seviyesine uygun küme bulur
          → Hem S4 hem S5 yakalanabilir
```

---

## 4. Küme (K) Nedir? Nasıl Okunur?

### Tanım

**K38** = HDBSCAN'ın numaralandırdığı 38. küme.
Sayının kendisi sıralama veya önem belirtmiyor — sadece bir etiket.

### Etiket Formatı: `K38 (%15)`

```
K38       → Küme numarası 38
(%15)     → Bu kümedeki müşterilerin test işlemlerinde
             fraud oranı %15
             
Referans: Global fraud oranı %0.95
K38'de:   %15 → 15.8 kat daha yüksek 🚨
```

### Küme Profili Nasıl Okunur?

```
┌──────────────────────────────────────────────────────┐
│  Küme │    Tip │  Müş │ OrtTrm │  Fraud% │ Saflık │ Gang
├──────────────────────────────────────────────────────┤
│    23 │     S4 │    4 │      2 │   9.17% │ 100.0% │ 5094
└──────────────────────────────────────────────────────┘

Küme 23:
  Tip    = S4 → Organize çete (ortak terminal var)
  Müş    = 4 kişi bu kümede
  OrtTrm = 2 → Bu 4 kişinin 2+ üye tarafından kullanılan ortak terminal
  Fraud% = %9.17 → Bu 4 kişinin işlemlerinin %9.17'si fraud
  Saflık = %100 → Hepsi aynı gerçek çetenin üyesi (doğrulandı!)
  Gang   = 5094 → Simülatörün atadığı gerçek çete kimliği
```

### Tehdit Tipi Nasıl Belirleniyor?

```python
if n_shared_terminals >= 2 and n_customers >= 3:
    → S4: Organize Çete
    # Birden fazla ortak terminal + 3+ üye = bipartite clique imzası

elif avg_terminal_diversity > 5:
    → S5: Kurye Ağı
    # Üye başına 5+ farklı terminal = kurye rotası imzası

else:
    → Bilinmiyor (??)
```

---

## 5. Başarı Metrikleri

### Adjusted Rand Index (ARI)

Kümelerin gerçek çete etiketleriyle ne kadar örtüştüğünü ölçer.
Rastgele eşleşmeyi matematiksel olarak sıfırlar.

```
ARI = 1.0  → Mükemmel eşleşme (kümeler = çeteler)
ARI = 0.0  → Rastgele kadar başarı
ARI < 0.0  → Rastgele'den kötü
```

**Neden bizimki düşük (0.019)?**
- Test penceresi 27 gün — çetelerin %100'ü aktif değil
- 439 kümelenmiş müşteri içinde sadece 46'sı gerçek çete üyesi
- Geri kalan kümelenmiş müşteriler S1/S2/S3 fraud'ları
  (çete değil, ama şüpheli davranış gösteriyor)

### Coverage (Kapsama)

```
14 / 25 = %56
```

25 gerçek çeteden 14'ünü bulduk. Bu gerçekçi bir başarı —
kalan 11'i test penceresinde yeterli aktivite göstermiyor.

---

## 6. Teorik Üst Sınır

%100 coverage mümkün değil. Neden?

```
183 günlük simülasyon
Test seti: sadece son 27 gün (gün 156-182)

Eğer GANG_X gün 20-90 arasında aktifse:
→ Test setine DÜŞMEZ
→ fraud_prob = 0 → suspicion = 0
→ Kümeleme adayı bile olamaz
→ Tespit edilmesi matematiksel olarak imkansız
```

**Pratik üst sınır:** ~%70-75 (tam veri ile, doğru pencerede)

**Gerçek banka senaryosunda:** Sürekli akan veri, haftalık/aylık
pencereler, temporal GNN ile bu sınır yukarı çekilir.

---

## 7. Çıktılar ve Kullanım

| Dosya | Format | Kullanım |
|-------|--------|----------|
| `galaxy_map.html` | HTML | Analist görselleştirmesi |
| `galaxy_map_2d.csv` | CSV | Dashboard koordinatları |
| `threat_networks.json` | JSON | Orion API beslemesi |
| `cluster_summary.csv` | CSV | Raporlama ve filtreleme |

### threat_networks.json Yapısı

```json
{
  "cluster_id": 23,
  "threat_type": "S4_organized_crime",
  "n_customers": 4,
  "n_shared_terminals": 2,
  "customers": [1847, 2931, 412, 3876],
  "shared_terminals": [3201, 3445],
  "dominant_gang_id": 5094,
  "purity": 1.0,
  "fraud_density": 0.0917,
  "total_amount": 12450.75,
  "active_period": "gün 158–177"
}
```

---

## 8. Özet: "Bataklığı Kurutma" Felsefesi

```
Geleneksel yaklaşım:
  İşlem bazlı kural → "Bu tutar yüksek, fraud olabilir"
  → Bireysel tespitler, çete bağlantısı yok

Project Serpico yaklaşımı:
  Graf yapısı → Embedding → Kümeleme → Tehdit Ağı
  → "Bu 4 müşteri organize hareket ediyor,
     aynı 2 terminali paylaşıyorlar,
     %9 fraud oranıyla şüpheli,
     gerçek çete üyeleri olduklarını doğruladık"

Fark: Tek balık yakalamak vs bataklığı kurutmak.
```
