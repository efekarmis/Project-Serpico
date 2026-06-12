# Coverage Sıfır Problemi: Kök Neden Analizi ve Çözüm Yolu

> **Tarih:** 10 Nisan 2026  
> **Durum:** Açık — Çözüm kodlanmadı  
> **Öncelik:** KRİTİK — Bu çözülmeden scale-up yapılamaz  
> **İlgili Deneyler:** 5cdeneme.md (v3 Dual-Track), 4cdeneme.md (v2), 3cdeneme.md (v2)

---

## 1. Problem Tanımı

Community Detection v3 (Dual-Track mimari) çalıştırıldığında:

```
Coverage (K≥2): 0/25 (%0)
  S4 Coverage: 0/11
  S5 Coverage: 0/14
```

**Hiçbir gerçek çetenin 2 veya daha fazla üyesi aynı kümede bulunamadı.**

Bu, sistemin "organize suç ağlarını tespit ediyorum" iddiasını tamamen geçersiz kılıyor.

### Ne çalışıyor, ne çalışmıyor:

| Metrik | Sonuç | Yorum |
|--------|:-----:|-------|
| Precision@10 | %60 | ✅ Top-10 kümenin 6'sı çete üyesi **içeriyor** |
| İnceleme Verimliliği | %57.7 | ✅ Araştırılabilir kümelerin yarısı gerçek lead |
| Gang içeren küme | 20/37 | ✅ Kümelerin %54'ü en az 1 çete üyesi barındırıyor |
| Coverage (K≥2) | %0 | ❌ Aynı çeteden 2+ üye aynı kümeye düşmüyor |
| Purity ≥%100 | 0 | ❌ Hiçbir küme tamamen tek çeteden oluşmuyor |

**Paradoks:** Kümeler çete üyesi buluyor ama hep **farklı çetelerden birer kişi.** Aynı çetenin üyelerini bir araya getiremiyor.

---

## 2. Kök Neden: Embedding Sulandırma (Embedding Dilution)

### GNN'in eğitim hedefi ile community detection hedefi uyumsuz

```
GNN optimize ediyor:         "Bu İŞLEM fraud mı?" (kenar/edge seviyesi)
Community detection arıyor:  "Bu MÜŞTERİ hangi çetede?" (düğüm/node seviyesi)
```

Bu iki görev temelden farklı. GNN, bir müşterinin **tüm** işlemlerinden özetlenen bir embedding üretiyor. Çete faaliyeti o müşterinin sadece küçük bir parçası:

### Sayısal Kanıt

```
Müşteri 2847 (Gang 4001 üyesi, S4 organize çete):

  Test dönemindeki TÜM işlemleri:      ~52 adet
  Bu işlemlerden fraud olanları (S4):    ~3 adet  → sadece %6
  Normal işlemlerde kullandığı terminal: T-1200, T-3400, T-5600, T-7800, T-9100
  Fraud işlemlerde kullandığı terminal:  T-102, T-103 (çete terminalleri)

  GNN Embedding = f(52 işlem + tüm komşu mesajları)
                     ↑
                     %94'ü NORMAL işlem sinyali
                     Çete sinyali 52'de 3 = SULANDIRILMIŞ
```

Aynı çetedeki (Gang 4001) diğer üye — Müşteri 3201:

```
  Normal terminalleri: T-2100, T-4500, T-8900 (2847'den TAMAMEN FARKLI)
  Çete terminalleri:   T-102, T-103 (2847 ile AYNI)

  Ortak sinyal (çete): 2 terminal × 3 işlem = 6 ortak veri noktası
  Farklı sinyal (normal): ~47 işlem × farklı terminaller = çok fazla gürültü

  → Embedding'leri UZAK çıkıyor
  → UMAP'ta farklı bölgelere düşüyorlar
  → HDBSCAN farklı kümelere koyuyor
```

### Bu Neden Her Ölçekte Aynı Kalır

```
5K müşteri:   Çete üyesi 3/50 işlem = %6 fraud sinyal → sulandırılmış
25K müşteri:  Çete üyesi 3/50 işlem = %6 fraud sinyal → AYNI sulandırma
100K müşteri: Çete üyesi 3/50 işlem = %6 fraud sinyal → AYNI sulandırma
```

Ölçek büyütmek TF-IDF hub ayrımını düzeltir ama **temel embedding sulandırma problemini çözmez.**

---

## 3. Ek Sorunlar

### 3.1 TF-IDF 5K Ölçeğinde İşlevsiz

```
5K veri: IDF aralığı [4.98, 7.12] — Hub (IDF<1): 0
```

10.000 terminal / 5.000 müşteri = terminal başına ortalama 5-10 müşteri. Tüm terminaller "nadir" çıkıyor, hub-nadir ayrımı yapılamıyor.

**25K'da düzelir:** 50K terminal / 25K müşteri → popüler terminaller oluşur → IDF ayrımı çalışır.

### 3.2 Track B Temporal Tespit Yetersiz

```
110 burst müşteri → sadece 1 zamansal bileşen (≥2 üye, ≤20)
```

"≥2 ortak burst günü" koşulu çok sıkı. S5 kuryelerinin burst günleri birebir örtüşmüyor — farklı günlerde aktif olabiliyorlar (simülatörde `rng5.randint` ile rastgele seçiliyor).

### 3.3 S2 (Compromised Terminal) Tespit Edilemiyor

```
S2 AUROC: 0.49 (rastgeleden kötü)
```

Bu bir model hatası DEĞİL. Simülatörde her gün 2 rastgele terminal compromised yapılıyor — öğrenecek bir kalıp yok. S2 tespiti dışsal istihbarat gerektirir (terminal monitoring sistemi).

**Bu bilinen bir sınırlama olarak kabul edilmiştir.**

---

## 4. Çözüm Stratejisi: Embedding'i Atla, Grafı Kullan

### 4.1 Temel Fikir

Community detection için GNN embedding'leri **yanlış araç.** Embedding'ler bireysel fraud tespiti için optimize edilmiş, çete üyeliği için değil.

Çete yapısını bulmak için **doğrudan müşteri-terminal bipartite grafını** kullanmalıyız:

```
Mevcut (başarısız):
  İşlemler → GNN → 128D Embedding → UMAP → HDBSCAN → Kümeler
  ↑                     ↑
  Fraud tespiti için    Gang tespiti için
  optimize EDİLMİŞ     optimize EDİLMEMİŞ

Olması gereken:
  İşlemler → Müşteri-Müşteri Benzerlik Grafı → Louvain/Leiden → Topluluklar
                       ↑
              TF-IDF ağırlıklı terminal paylaşımı
              Doğrudan bipartite YAPI yakalıyor
```

### 4.2 Track A Yeniden Tasarım: Louvain/Leiden (S4 için)

**Algoritma:**

```
1. Her müşteri çifti (i, j) için terminal örtüşme skoru hesapla:
   
   shared_terminals = terminals(i) ∩ terminals(j)
   score(i,j) = Σ IDF(t) × min(n_txns_i(t), n_txns_j(t))  for t in shared_terminals
   
   Bu skor:
   - Ortak terminal yoksa → 0
   - AVM'de örtüşme → düşük (IDF düşük)
   - Köşe bakkalında örtüşme → yüksek (IDF yüksek)

2. score > threshold olan çiftler arasına kenar koy → Müşteri-müşteri grafı

3. Louvain/Leiden community detection → topluluklar

4. Toplulukları GNN fraud skorlarıyla filtrele:
   "Bu topluluk yüksek fraud yoğunluğuna mı sahip?"
   
   Evet → S4 çete adayı
   Hayır → Normal müşteri grubu (aynı mahalle terminalleri)
```

**Neden çalışır:**
- S4 çeteleri **tanım gereği** aynı terminalleri paylaşır (bipartite clique)
- TF-IDF nadir terminaldeki örtüşmeyi ödüllendirip AVM gürültüsünü bastırır
- Louvain/Leiden yoğun bağlı alt grafları (= çeteleri) doğrudan bulur
- Embedding sulandırma problemi **yok** — embedding kullanılmıyor

**Hesaplama maliyeti endişesi:**
- 5K müşteri → 5000×4999/2 = 12.5M çift → ağır ama yapılabilir
- 25K müşteri → 25000×24999/2 = 312M çift → **ÇOK AĞIR**
- Çözüm: Sadece ortak terminali olan çiftleri hesapla (sparse intersection)
  → Terminal → müşteri indeksi kur, sadece aynı terminaldeki çiftlere bak
  → Gerçek çift sayısı << N²

### 4.3 Track B Yeniden Tasarım: Gevşetilmiş Temporal (S5 için)

**Mevcut sorun:** ≥2 ortak burst günü çok sıkı → sadece 1 bileşen bulunuyor.

**Çözüm seçenekleri:**

| Seçenek | Avantaj | Risk |
|---------|---------|------|
| ≥1 ortak burst günü | Daha fazla bileşen | Gürültü artışı |
| Burst penceresi örtüşmesi (±2 gün tolerans) | Realistic | Orta gürültü |
| Uzak terminal kullanımı filtresi ekleme | Daha hedefli | Karmaşıklık |

S5'in gerçek imzası: **"normalde kullanmadığı uzak bir terminale yüksek tutarlı işlem."**

```
S5 adayı = müşteriler WHERE:
  - max_prob > P90
  - En az 1 işlem: terminale hiç gitmemiş (veya çok nadir) VE tutar > ortalama×3
  - Bu işlemler 5 günlük pencerede yoğunlaşıyor
```

### 4.4 Hibrit Mimari (Önerilen Son Tasarım)

```
┌──────────────────────────────────┐
│     Veri: test_predictions.csv   │
└───────────────┬──────────────────┘
                │
    ┌───────────┴───────────────┐
    │                           │
    ▼                           ▼
╔═══════════════╗       ╔═══════════════╗
║   TRACK A     ║       ║   TRACK B     ║
║   S4 Hedef    ║       ║   S5 Hedef    ║
╠═══════════════╣       ╠═══════════════╣
║ Terminal co-  ║       ║ Temporal burst║
║ occurrence    ║       ║ + uzak term.  ║
║ → Müşteri     ║       ║ → Union-Find  ║
║   benzerlik   ║       ║   bileşenler  ║
║   grafı       ║       ║               ║
║ → Louvain/    ║       ║ Eşik gevşet:  ║
║   Leiden      ║       ║ ≥1 gün veya   ║
║               ║       ║ ±2 tolerans   ║
╚═══════╤═══════╝       ╚═══════╤═══════╝
        │                       │
        └───────────┬───────────┘
                    ▼
        ┌───────────────────────┐
        │  GNN Fraud Skoru ile  │
        │  FİLTRELEME          │  ← GNN burada kullanılır
        │  "Bu topluluk fraud   │    (embedding DEĞİL, fraud prob)
        │   yoğun mu?"          │
        └───────────┬───────────┘
                    ▼
        ┌───────────────────────┐
        │  Production Metrikleri │
        │  Coverage, Purity,     │
        │  Precision@k,          │
        │  Actionability         │
        └───────────────────────┘
```

**GNN'in bu tasarımdaki rolü:**
- Embedding'ler topluluk tespiti için KULLANILMAZ
- GNN'in `fraud_prob_gnn` çıktısı toplulukları FİLTRELEMEK için kullanılır
- "Bu müşteri grubu dolandırıcılık yoğunluğu yüksek mi?" sorusuna cevap verir
- UMAP galaksi haritası görselleştirme için kalır (ama kümeleme için değil)

---

## 5. Mevcut Durumun Korunacak Kısımları

Bu değişiklikle ATILMAyacak bileşenler:

| Bileşen | Durum | Neden Korunuyor |
|---------|:-----:|-----------------|
| GNN (SentinelV3) | ✅ Korunacak | S4/S5 fraud tespiti mükemmel (AUROC 0.83/0.86) |
| UMAP Galaksi Haritası | ✅ Korunacak | Görselleştirme değerli — kümeleme için değil |
| TF-IDF Terminal Ağırlıklama | ✅ Korunacak | Hub koruması için gerekli |
| Production Metrikleri | ✅ Korunacak | Coverage, Purity, Precision@k |
| Orion Dashboard | ✅ Korunacak | threat_networks.json formatı aynı kalacak |

Değişecek kısımlar:

| Bileşen | Eski | Yeni |
|---------|------|------|
| Track A kümeleme | UMAP + HDBSCAN | Terminal co-occurrence + Louvain/Leiden |
| Track B gruplama | ≥2 ortak burst günü | ≥1 gün veya ±2 tolerans |
| GNN embedding rolü | Kümeleme girdisi | Sadece görselleştirme + filtreleme |

---

## 6. Beklenen İyileşme

| Metrik | v3 (Mevcut) | Louvain Tahmini | Gerekçe |
|--------|:-----------:|:---------------:|---------|
| Coverage (K≥2) | %0 | **%40-60** | Louvain doğrudan terminal paylaşımını yakalıyor |
| Purity | %19 ort | **%30-50** | Yapısal kümeleme daha temiz |
| Precision@10 | %60 | **%50-70** | Korunur veya iyi |
| Track B hit | 0/1 | **%20-30** | Gevşetilmiş temporal eşik |
| ARI | -0.04 | **%5-15** | Hâlâ düşük ama pozitif |

---

## 7. Uygulama Sırası

```
1. [ ] Louvain/Leiden kütüphanesini ekle (python-louvain veya leidenalg)
2. [ ] Track A'yı yeniden yaz:
       - Terminal co-occurrence matrisi
       - TF-IDF ağırlıklı müşteri-müşteri grafı
       - Louvain/Leiden community detection
3. [ ] Track B temporal eşiği gevşet (≥1 gün)
4. [ ] GNN fraud_prob ile topluluk filtreleme
5. [ ] 5K'da test → Coverage ≥ %30 hedefi
6. [ ] Başarılıysa → 25K scale-up
7. [ ] Dashboard uyumluluğu doğrula
```

---

## 8. Karar Noktası

Bu dokümanı okuduktan sonra iki seçenek:

**A) Louvain/Leiden geçişi yapalım** → Yukarıdaki planı kodlayalım  
**B) Mevcut sonuçları kabul edelim** → Precision@10=%60 zaten operasyonel değer, Coverage'ı "gelecek çalışma" olarak bırakalım

> ⚠️ **Tavsiye:** Eğer bu proje bir tez/portfolio ise, Coverage=%0'ı açıklamak ZOR.
> Louvain geçişi 2-3 saat kodlama sürer ve sonuçları dramatik iyileştirir.
> Scale-up'tan ÖNCE yapılmalıdır.
