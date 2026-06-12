# Community Detection Analizi: Coverage=%4 Neden?

**Tarih:** 7 Haziran 2026  
**Script:** `src/sentinel/community_detection.py` (Dual-Track v3)  
**Girdi:** `data/processed/node_embeddings.pt` + `data/processed/test_predictions.csv`  
**GNN:** SentinelV3 (13-feat Config C) — Val AUPRC=0.3480

---

## 1. Test Dönemi: Aktif Çete Sayısı

Test seti: gün 156–182 (27 gün). Simülasyondaki 61 S4 çetesi + 95 S5 kampanyasının
(toplam 156 ağ) yalnızca küçük bir kısmı test dönemiyle örtüşüyor.

| Senaryo | Test'te Aktif | Toplam Simüle | Test'e Düşen Oran |
|---|---|---|---|
| S4 (Organize Çete) | **11** | 61 | %18 |
| S5 (Kurye Ağı) | **14** | 95 | %15 |
| **Toplam** | **25** | 156 | %16 |

### S4 Yapısı (11 aktif çete)

- Toplam fraud işlem: 168 (ortalama 15.3 işlem/çete)
- Gang başına test üyesi: ort. 6.3, med. 5, max. 18
- **1 üyeli çete yok** — tüm 11'i teorik olarak tespit edilebilir (K≥2 üye var)

### S5 Yapısı (14 aktif kampanya)

- Toplam fraud işlem: 128 (+ 534 ısınma işlemi label=0)
- Gang başına test üyesi: ort. 2.9, med. 2.5, max. 4
- **1 üyeli kampanya: 1 (Gang 5081)** — bu K≥2 kriteri gereği asla tespit edilemez
- **≥2 üyeli kampanya: 13** — teorik olarak tespit edilebilir

### Kampanya Pencere Dağılımı

Burst tespitinin çalışması için kuryeler aynı günlerde aktif olmalı:

| Gang | Üye | İşlem | Gün Aralığı | Pencere |
|---|---|---|---|---|
| 5081 | 1 | 2 | 156-157 | 1 |
| 5082 | 2 | 4 | 156-157 | 1 |
| 5084 | 2 | 5 | 156-157 | 1 |
| 5085 | 4 | 6 | 156-156 | **0** |
| 5086 | 2 | 5 | 171-173 | 2 |
| 5087 | 3 | 11 | 169-173 | 4 |
| 5088 | 4 | 16 | 167-172 | 5 |
| 5089 | 2 | 13 | 173-178 | 5 |
| 5090 | 2 | 8 | 177-181 | 4 |
| 5091 | 2 | 14 | 172-176 | 4 |
| 5092 | 4 | 15 | 167-171 | 4 |
| 5093 | 4 | 13 | 172-176 | 4 |
| 5094 | 4 | 8 | 180-182 | 2 |
| 5095 | 4 | 8 | 180-182 | 2 |

---

## 2. Track B Neden 0/14 S5 Yakaladı?

Track B dört sıralı filtreye sahip. Her filtre S5 sinyalini ayrıca kaybediyor.

### Filtre Zinciri Analizi

```
Tüm test müşterileri: 4,950 aktif
    ↓ P95 günlük burst eşiği (0.0377)
Burst müşteri: 759
    ↓ Track A hariç
Burst (A dışı): 647
    ↓ P90 şüphe eşiği
Hayatta kalan: 113
    ↓ Union-Find (≥2 ortak burst günü)
Zamansal bileşen: 2 küme → 0 S5 çetesi
```

### Neden Kötü: İçi Asimetrik Olasılıklar

Bu analiz mevcut veride gözlemlenen en kritik bulgudur.  
**Aynı kampanyadaki kuryelerden yalnızca birisi GNN tarafından yüksek olasılıklı işaretleniyor:**

| Gang | Müşteri | max_prob | Durum |
|---|---|---|---|
| 5082 | 988 | 0.0034 | **GNN körü** — burst eşiğine asla ulaşamaz |
| 5082 | 2603 | 0.9999 | Tespit edildi |
| 5084 | 1963 | 1.0000 | Tespit edildi |
| 5084 | 3412 | 0.0072 | **GNN körü** |
| 5085 | 854 | 0.9993 | Tespit edildi |
| 5085 | 3153 | 0.0038 | **GNN körü** |
| 5092 | 902 | 0.0012 | **GNN körü** |
| 5092 | 1848 | 0.0183 | **GNN körü** |
| 5092 | 2642 | 0.0014 | **GNN körü** |
| 5092 | 3739 | 0.0041 | **GNN körü** |
| 5095 | 72 | 0.0012 | **GNN körü** |
| 5095 | 1386 | 0.0040 | **GNN körü** |
| 5095 | 1481 | 0.0008 | **GNN körü** |
| 5095 | 2272 | 0.9999 | Tespit edildi |

**Gang 5092 ve 5095 tamamen görünmez** — tüm üyelerin max_prob < 0.02.  
Bu üyeler P95 burst eşiği (0.0377) altında kaldığı için hiçbir filtreden geçemezler.

### Asimetri Sebebi: S5 Hijacking Mekanizması

S5'te her kurye **farklı uzak bir terminale** yönlendirilir (blueprint tasarımı). Bu,  
kurye-terminal çiftinin komşuluk bağlamını tekil kılar. GNN, yeni bir terminale  
ilk kez giden bir kurye için çok az mesaj alır → düşük fraud olasılığı üretir.

Aynı kampanyadaki iki kurye farklı terminallerde olduğundan GNN'in bunları  
**birbirine bağlayan hiçbir mesaj iletim yolu yoktur**. Bir kurye yakalanırken  
diğeri tamamen görünmez kalır.

### Union-Find Eşiği: Çok Sıkı

`n_overlap >= 2` → iki müşteri aynı günde burst yapmalı, bu **iki kez** olmalı.  
Ama çoğu S5 kampanyası 1-2 günlük pencerede (bkz. yukarıdaki tablo).  
Kısa kampanyalarda iki kurye:
- Burst olarak işaretlenebilirse (engel: asimetrik prob)
- Aynı günde burst yapmalı (engel: kampanya süresi)
- Bu tam olarak 2 gün boyunca olmalı (engel: eşik değeri sıkı)

**Tüm bu engelleri aynı anda aşabilen S5 grubu: 0/14**

### Track B'nin Bulduğu 2 Bileşen

2 bileşen bulundu ama bunlar S5 gerçek gang üyeleriyle örtüşmedi.  
Bunlar büyük olasılıkla S3 (hesap çalma) veya S1 müşterilerinin zaman örtüşmesidir —  
şans eseri aynı günlerde yüksek skor alan farklı fraud tipi müşteriler.

---

## 3. Track A Neden 1/11 S4 Yakaladı?

Track A'nın başarısız olduğu yapısal nedenler:

### P95 Eşiği: 250 Aday Yeterli Değil

S4 fraud AUROC = 0.8748. Bu iyi bir sıralama metriği ama embedding **mesafesi**  
garantilemez. P95 eşiği = 0.0204 → 250 müşteri seçiliyor.

Test döneminde 11 S4 çetesi × ort. 6.3 üye = ~69 üye. Bu üyelerin **tümünün**  
P95 içine girmesi gerekiyor. Ama P95 = %5 üst kesim → 250 kişide 11 çetenin  
69 üyesi olacak kadar "konsantre" şüphe skoru oluşması şart.

### HDBSCAN: 35 Küme Buldu, 7'sinde S4 İmzası Var

HDBSCAN 35 küme üretti. Terminal TF-IDF doğrulamasında yalnızca 7 küme  
"S4 olarak sınıflandırıldı" (terminal sharing score > 0). Bu 7 kümenin  
yalnızca 1'i gerçek bir S4 çetesiyle K≥2 örtüşüyor.

**Sorun:** Terminal paylaşım skoru > 0 → kümedeki üyeler ortak terminal  
kullandı. Ama bu terminal, farklı S4 çetelerine ait üyeler arasında da  
paylaşılmış olabilir. HDBSCAN kümeleri çete sınırlarına göre değil,  
embedding mesafesine göre oluşuyor.

### Embedding Ayrışmama Sorunu

Blueprint'in "Embedding Ayrışmama Riski" bölümünde öngörülen problem:

> GNN iyi AUROC üretebilir ama üyelerin embedding uzayında birbiriyle
> yakın olması garantili değildir. Fraud sinyali edge level'da öğrenilir;
> node embedding'ler aggregation yoluyla oluşur. Aynı S4 çetesinin iki
> üyesi ortak terminale gidiyorsa benzer embeddingler almalı — ama bu
> benzerlik UMAP+HDBSCAN için yeterince güçlü olmayabilir.

128 boyutlu uzayda cosine UMAP (n_neighbors=30) ile 10D'ye indirgeme  
ve ardından HDBSCAN kümeleme — bu iki adımlı indirgemede gang sinyali  
zayıflıyor olabilir.

---

## 4. Metrikler Özeti

| Metrik | Değer | Yorum |
|---|---|---|
| Coverage (K≥2) | 1/25 (%4) | Çok düşük — ana sorun |
| S4 Coverage | 1/11 (%9) | Embedding ayrışmama |
| S5 Coverage | 0/14 (%0) | Asimetrik GNN + sıkı threshold |
| Precision@5 | %40 | İyi — flaglenen kümeler gerçek fraud içeriyor |
| Precision@10 | %60 | Çok iyi |
| İnceleme Verimliliği | 15/24 (%62.5) | Güçlü — false positive az |
| ARI | -0.0147 | Beklenen; gang sınırı küme sınırıyla örtüşmüyor |

**Paradoks:** Coverage düşük ama Precision yüksek. Sistem az gang buluyor  
ama bulduklarını doğru buluyor. Bu operasyonel açıdan kritik bir ayrım.

---

## 5. Coverage Düşüklüğünün Kök Nedenleri

### Neden 1 — GNN Sıralama ≠ Embedding Kümelenme

AUROC=0.87 sıralama kalitesini ölçer. "S4 üyesi normal müşteriden daha yüksek  
sıralanıyor mu?" sorusunun cevabı evet. Ama "Aynı S4 çetesindeki iki üye  
embedding uzayında birbirine yakın mı?" sorusunun cevabı garanti değil.

Mevcut loss fonksiyonu (Focal Loss) sadece bireysel fraud sınıflamasını optimize  
eder. Gang-level birlikteliği (contrastive loss) optimize etmez.

### Neden 2 — S5 İçi Asimetrik Sinyal

Aynı kampanyada bazı kuryeler GNN'e "görünür" bazıları değil. Bu S5 blueprint  
tasarımının bir sonucu: her kurye farklı uzak terminale gidiyor. GNN bu kuryeleri  
birbiriyle bağlayan mesaj yolu üretemiyor.

### Neden 3 — Küçük Gang Boyutu + Sıkı Eşik Kombinasyonu

S5 ort. 2.9 üye/kampanya → Coverage için 2'nin yakalanması gerekiyor.  
P95 burst + P90 şüphe filtresi → sıkı zincirleme. Her filtre S5 sinyalini azaltıyor.

### Neden 4 — Test Periyodunun Kısalığı

27 günlük test periyodunda 25 çete aktif. Her çete ortalama 3-5 gün aktif.  
Genel nüfus (4950 aktif müşteri) büyük → şüpheli olanlar "boğuluyor".

---

## 6. Tezde Nasıl Çerçevelenmeli

### Coverage Düşüklüğü — Neyin Kanıtı Değil

Coverage=%4 şunu kanıtlamıyor:
- GNN'in başarısız olduğunu
- Modelin yanlış tasarlandığını
- Sonuçların anlamsız olduğunu

### Coverage Düşüklüğü — Neyin Kanıtı

Coverage=%4 şunu gösteriyor:

1. **Sıralama başarısı ile kümeleme başarısı ortogonaldir.** Bir model  
   yüksek AUROC'la bireysel fraud'ları sıralar ama gang membership'i  
   embedding uzayına yansıtamayabilir. Bu iki optimizasyon hedefi arasındaki  
   temel gerilimdir.

2. **S5 kurye ağları tek-akımlı sistemler için yapısal olarak zordur.**  
   Her kurye farklı terminal kullandığından, sistem kuryeler arasındaki  
   bağlantıyı sadece zaman örtüşmesinden çıkarmak zorunda kalır. Bu sinyal  
   çok zayıf (az gün, küçük ganglar).

3. **Precision@10=%60 ve İnceleme Verimliliği=%62.5 — operasyonel değer var.**  
   Sistem bulunan tehditleri doğru sınıflandırıyor. Fraud dedeksiyonu  
   perspektifinden "az ama doğru" tercih edilebilir bir profil.

### Önerilen Tez Dili

> *"Dual-Track community detection sistemi Coverage=%4 elde etmiştir. Bu düşük  
> değer iki yapısal faktörden kaynaklanmaktadır: (1) GNN'in bireysel fraud  
> sıralaması için optimize edilmesi, gang-level embedding ayrışmasını garanti  
> etmemektedir; (2) S5 kurye ağlarındaki 'farklı terminal' tasarımı, sistem  
> içi mesaj iletiminin kuryeler arasında bağlantı kurmasını engellemektedir.  
> Buna karşın Precision@10=%60 ve inceleme verimliliği=%62.5 operasyonel  
> açıdan anlamlı bir tespit kapasitesi göstermektedir. Gelecek çalışmalar için  
> gang-level contrastive loss ve multi-task öğrenme (sıralama + kümeleme ortak  
> optimizasyonu) Coverage'ı artırmak üzere araştırılabilir."*

---

## 7. Olası İyileştirme Yönleri

Bu bölüm teze "Gelecek Çalışma" olarak eklenebilir; mevcut scope dışındadır.

| Yön | Ne Çözer | Maliyet |
|---|---|---|
| **Gang-level contrastive loss** | Aynı gang üyelerini embedding'de yaklaştırır | GNN yeniden eğitimi |
| **P95 → P80 burst eşiği** | S5 üyelerinin filtreden çıkmasını önler | Daha fazla false positive |
| **Union-Find: ≥1 ortak gün** | Kısa S5 kampanyaları yakalanır | Daha fazla gürültü küme |
| **DBSCAN yerine GMM kümeleme** | Yumuşak atama → S4 gang sınırlarına daha iyi uyum | Parametre hassasiyeti |
| **Temporal GNN (snapshot)** | S5 temporal yapısını explicit öğrenir | Büyük mimari değişiklik |

---

*Bu dosya, `docs/denemeler/7hazirandeneme1.md` çıktısından ve  
`src/sentinel/community_detection.py` kodu incelemesinden elle derlenmiştir.*
