# Proje Serpico — Final Denetim Raporu (Teslim Öncesi)

**Tarih:** 2026-06-12
**Kapsam:** Salt-okunur denetim + karar raporu. Kod değişikliği ve eğitim koşusu YOK.
**Dondurulan sonuçlar (v1):** Altın Test (S4 ΔAUROC=+0.1907, S5 ΔAUROC=+0.0664, seed=42), ablasyon (Config A/B/C), V5 kapanış kararı, community detection (Coverage 1/25, P@10 %50).

---

## FAZ 0 — Yedek ✅

- Tüm çalışma ağacı commit'lendi: `a0ae53f` — "v1 sonuçları donduruldu: altın test, ablasyon, community detection, V5 kapanış" (69 dosya, checkpoints dahil).
- Tag: **`v1-frozen-results`** oluşturuldu.
- `data/raw` + `data/processed` gitignore'da olduğundan git'e girmedi; tamamı **`backups/v1/data/`** altına kopyalandı (173MB).
- `backups/` gitignore'a eklendi (ikinci küçük commit).
- Geri dönüş yolu: `git checkout v1-frozen-results` + `backups/v1/data` → `data/`.

## FAZ 1 — Tam Okuma ✅

Aktif pipeline baştan sona okundu (archive/ hariç):

| Dosya | Satır | Rol |
|---|---|---|
| `simulator/generate_data.py` | 670 | Sentetik veri + S1-S5 fraud enjeksiyonu + sağlık kontrolleri |
| `src/sentinel/feature_engineering.py` | 398 | 13 aktif edge feature (V4/V5 hesaplanıyor ama modele verilmiyor), train-only scaler |
| `src/sentinel/node_features.py` | 125 | 5 node feature, yalnız train'den hesaplanıyor |
| `src/sentinel/model.py` | 356 | SentinelV2 (legacy) + SentinelV3 (SAGE + 2×GATv2, edge-aware attention) |
| `src/sentinel/train_golden_test.py` | 704 | Altın test: XGB baseline vs GNN, senaryo bazlı AUROC/AUPRC, çıktı kaydı |
| `src/sentinel/ablation_test.py` | 666 | Config A/B/C ablasyonu (başlıkta "tekrar koşma" uyarısı mevcut) |
| `src/sentinel/community_detection.py` | 1144 | Dual-track (UMAP+HDBSCAN / temporal burst), KPI üretimi |
| `src/sentinel/loss_functions.py` | 113 | FocalLoss tanımı |
| `src/sentinel/__init__.py` | 12 | Paket exportları |
| `check_merge.py` (kök) | 95 | S2 görünürlük teşhis script'i (tek seferlik) |
| `diag_s2.py` (kök) | 378 | S2 teşhis script'i (bellek notuna göre item-1'de bilinen bug var; arşivlik) |
| **Toplam (aktif çekirdek)** | **4661** | |

`src/orion/` (Streamlit dashboard, ~8 dosya) görselleştirme katmanı olduğundan ve metrik üretmediğinden tam okuma kapsamı dışında bırakıldı; `data_loader.py` sadece hazır CSV/JSON okur.

## FAZ 2 — Sorun Envanteri ✅

### 2a. Bilinen sorunların güncel durumu

| # | Sorun | Durum | Kanıt (satır referansları) |
|---|---|---|---|
| 1 | Terminal degree spike | **Düzeltilmedi** (model tarafında hafifletildi) | Hijack terminal ataması: `generate_data.py:276` (S4), `:426` (S5). Hafifletme: `terminal_tx_freq_1d` özellik listesinden çıkarıldı (`feature_engineering.py:29-31`); ablasyon dokümanı §6 spike'a bağımlı olunmadığını gösteriyor. Spike graf yapısında duruyor — bu zaten senaryonun imzası. |
| 2 | V4 özellik sızıntısı | **DÜZELTİLDİĞİ DOĞRULANDI** | `customer_unique_terminals_7d` / `terminal_unique_customers_7d` `ENGINEERED_FEATURES`'ta yok (`feature_engineering.py:45-51`, yorum satırı); hesaplamaları `closed='left'` ile temporal-safe (`:299`, `:324`); model `edge_feat_dim=len(ENGINEERED_FEATURES)=13` (`train_golden_test.py:279`); checkpoint config'i 13 özellik adı içeriyor; XGB de aynı 13'ü alıyor (`train_golden_test.py:110-112,162`). |
| 3 | Hijack'te TX_FRAUD==0 filtresi yok | **Düzeltilmedi** | S4 aday seçimi `generate_data.py:266`, S5 `:412` — `cust_day_idx` fraud filtresi içermiyor; ezme `:276-282` ve `:426-434`. **Aynı ailede iki kardeş sorun daha:** S2, S1'i ezer (`:499-505`); S3, S1/S2'yi ezer (`:517-524`). Ölçülen izler: S2 etiketli & tutar>220 → **4 işlem** (S1→S2); S3 etiketli & orijinal tutar>220 → **4 işlem** (S1→S3). S4/S5 ezmeleri veride iz bırakmaz (katalog tahmini ~35). Fraud/normal etiketi hiçbir işlemde bozulmuyor; yalnız senaryo atfı kayıyor (~%0,25'lik fraud alt kümesi). |
| 4 | Mule reuse ölü kodu | **Düzeltilmedi — ölü kod ampirik DOĞRULANDI** | `generate_data.py:320` `reusable = [m for m in previous_mules if m not in compromised_pool]` — her mule `:330`'da `compromised_pool`'a eklendiği için `reusable` daima boş; `:321-324` hiç çalışmaz. **Ölçüm: 334 S5 müşterisinden 0'ı birden fazla S5 gang'ında** (95 S5 kampanyası, tamamı ayrık). Sonuç: veride "tekrar eden kurye" deseni yok → spec'teki %30 iddiasıyla uyumsuz; community detection'ın kampanyalar-arası bağlantı kurma şansı yapısal olarak yok (S5 Coverage 0/14'ün nedenlerinden biri). |
| 5 | S5 fallback terminal seçimi üst sınırsız | **Kodda mevcut, veride HİÇ tetiklenmemiş** | Kod: `generate_data.py:352` `d_all > hop*0.5` üst sınırsız. Ölçüm (2b): tüm 883 S5 fraud işleminin mesafesi tasarım bandı [12, 48] içinde; max **47.01**, >48 olan işlem **0**. Işınlanma v1 veride yok — latent kod hijyeni sorunu. |
| 6 | `global_mean` fillna tek-satır sızıntısı | **Düzeltilmedi** (etki: 1 satır) | `feature_engineering.py:240` — `.fillna(df['TX_AMOUNT'].mean())` tüm veri ortalamasını kullanır; ama `shift(1)` sonrası NaN yalnızca kronolojik İLK satırda oluşur (gün 0, train içi). Test satırı etkilenmez. |

### 2b. S5 mesafe ölçümü (salt-okunur, `audit_s5_distance.py`)

Müşteri profili (x,y) ↔ işlem terminali (x,y) Öklid mesafesi; koordinatlar seed'li üreticiden birebir yeniden üretildi (müşteri seed=0, terminal seed=1). 1.754.689 işlem, 183 gün.

| Grup | n | Medyan | P90 | P99 | Max | >48 | Tasarım sınırı |
|---|---:|---:|---:|---:|---:|---:|---|
| Normal (senaryo 0) | 1.737.502 | 3,51 | 4,74 | 4,97 | 5,00 | %0 | r=5 yarıçapı ✔ |
| S1 fraud | 970 | 3,49 | 4,69 | 4,97 | 5,00 | %0 | terminal değişmez ✔ |
| S2 fraud | 9.072 | 3,47 | 4,75 | 4,98 | 5,00 | %0 | terminal değişmez ✔ |
| S3 fraud | 4.631 | 3,53 | 4,75 | 4,97 | 5,00 | %0 | terminal değişmez ✔ |
| S4 fraud | 1.097 | 6,35 | 8,87 | 11,06 | 12,37 | %0 | ≤13 (3-8 müşteri + <5 terminal) ✔ |
| **S5 fraud** | **883** | **26,77** | **38,85** | **45,33** | **47,01** | **%0** | birincil bant [12, 48] ✔ |
| S5 ısınma | 534 | 18,31 | 27,24 | 29,65 | 29,96 | %0 | bantlar [10,20]∪[20,30] ✔ |
| S5 fraud (sadece test) | 79 | 32,31 | 38,90 | 45,33 | 45,33 | %0 | ✔ |

Bant analizi: S5 fraud'ların **883/883'ü** tasarım bandında (<12: 0, >48: 0). **Karar girdisi: Sorun 5 için veri düzeltmesi gereksiz** — mevcut veri zaten "uzak ama ışınlanmasız" kurye imzası taşıyor; normal işlemlerle (≤5) mükemmel kontrast var.

### 2c. Yeni bulgular (katalog dışı)

**Önce olumlu doğrulamalar (savunma için güçlü):**
- ✅ `test_predictions.csv`'den TÜM senaryo metrikleri yeniden hesaplandı — `altin_test_final.md` tablosuyla **dört basamağa kadar birebir aynı** (S1-S5 + genel, XGB + GNN, AUROC + AUPRC).
- ✅ Test dönemi fraud sayıları birebir: S1=130, S2=1.469, S3=689, S4=168, S5=79; test satır sayısı 259.197 = CSV satır sayısı.
- ✅ `detection_metrics.json` ↔ `altin_test_final.md` community KPI'ları birebir (Coverage 1/25, P@5/10/20 = .40/.50/.50, verim 15/30, Track A 17/41, B 0/2, ARI −0.0295).
- ✅ Ablasyon dokümanı içsel tutarlı; XGB 13-feat değerleri (0.6812/0.8028) final altın testle aynı.

**Y1 — FocalLoss eğitimde hiç kullanılmıyor; çıktı yanıltıcı (ORTA).**
`train_golden_test.py:286-291` FocalLoss(alpha≈[1, 104], γ=2) oluşturulup ekrana basılıyor; ama `:382` `if hasattr(graph_data, 'edge_weight')` her zaman doğru (`build_graph` `:230-236` her koşuda set ediyor) → gerçek kayıp: **per-sample düz CE × (S4/S5 fraud'a 2,0; geri kalana 1,0)**. Sınıf-dengesizliği alpha'sı uygulanmıyor. Aynı yapı `ablation_test.py:306-309/372-376`'da. Sonuçlar geçerli (neyle eğitildiyse o); risk **tez metodoloji bölümünün "Focal Loss kullanıldı" demesi** — kod bunu desteklemez. *Savunmada utandırır mı: metodoloji yanlış yazılırsa EVET; doğru yazılırsa hayır.*

**Y2 — Transdüktif kurulum: mesaj iletimi grafı test kenarlarını içeriyor (ORTA, metodolojik konumlandırma).**
`build_graph` tüm kenarları (train+val+test) `edge_index`/`mp_edge_index`'e koyuyor (`train_golden_test.py:211-248`); eğitim forward'ı `:374-379` tüm grafı ve tüm `edge_attr`'ı (GATv2 attention'a) kullanıyor. Etiketler yalnız train'den, özellikler temporal-safe; ama **test döneminin graf YAPISI ve kenar öznitelikleri eğitim sırasında görülüyor** — klasik transdüktif GNN değerlendirmesi. Tezde "transductive evaluation" olarak açıkça adlandırılmalı ve limitation yazılmalı; aksi halde "temporal-safe" iddiasıyla yan yana savunma sorusu doğurur. Inductive/temporal dönüşüm = günlerce iş → kapsam dışı. *Utandırır mı: adlandırılmazsa orta risk; adlandırılırsa standart ve savunulabilir.*

**Y3 — GNN'e senaryo-bilgili 2× kayıp ağırlığı var, XGBoost'ta karşılığı yok (MİNÖR).**
`train_golden_test.py:229-236`. XGB yalnız global `scale_pos_weight` alıyor. Ablasyonda da aynı ağırlık uygulandığından konfigürasyonlar arası tutarlı; ama karşılaştırma asimetrisi tezde bir cümleyle beyan edilmeli ("cost-sensitive ağırlık her iki GNN koşusunda aynıdır; XGB'de senaryo ağırlığı yoktur").

**Y4 — Yanıltıcı yorum/docstring'ler (MİNÖR, davranış etkisi yok).**
`train_golden_test.py:90` "(16 özellik — V4 topolojik dahil)" ve `:141` "edge(16)+5+5=26 feature" — gerçek: 13 ve 23. `model.py:202` docstring varsayılanı 16. Tez şekillerinde 13/23 kullanılmalı.

**Y5 — Ablasyon yeniden üretilemezliği (MİNÖR-ORTA).**
`ablation_test.py:5-9` başlığı dürüstçe uyarıyor: mevcut kodla koşulursa A=C olur. 16-feat kod hali git geçmişinde yok (src/ ilk kez bugün commit'lendi). 16'lık liste mantıksal olarak yeniden kurulabilir (13 aktif + 3 TOPO) ama tarihsel koşu "olduğu gibi" tekrar edilemez. Tezde dipnot önerilir.

**Y6 — `community_detection_analiz.md` eski koşu rakamları taşıyor (ORTA, 10 dk'lık doc düzeltmesi).**
Doküman (7 Haziran): P@10=%60, verim 15/24=%62,5, ARI=−0.0147. Final seeded (12 Haziran, `detection_metrics.json`): P@10=%50, verim 15/30=%50, ARI=−0.0295. `altin_test_final.md` ikisini doğru ayırıyor; ama analiz dokümanındaki "tezde böyle çerçevele" alıntı bloğu ESKİ rakamları içeriyor — teze kopyalanırsa çelişki. *Utandırır mı: kopyalanırsa EVET — en ucuz düzeltme bu.*

**Y7 — Koşular-arası GNN varyansı iletişimi (MİNÖR, savunma hazırlığı).**
Ablasyon C GNN S4=0.8533 / S5=0.8801 vs final altın test 0.8719 / 0.8692 → fark ~±0.02. `altin_test_final.md`'deki "±0.005 GPU non-determinizm" bandı yalnız AYNI script'in tekrar koşuları için geçerli; farklı script farklı RNG akışı tüketir. Jüri iki tabloyu yan yana koyarsa hazır cevap gerekli: "yön ve büyüklük tutarlı (Δ +0.17 vs +0.19); mutlak değerler eğitim yörüngesine duyarlı."

**Y8 — Küçükler (MİNÖR, hiçbiri aksiyon gerektirmez):**
- S2 döngüsü `range(max())` (`generate_data.py:499`) — son gün (182) yeni compromise başlatmaz; önemsiz.
- `community_detection.py:783-789` `detection_map` hesaplanıp kullanılmıyor (ölü değişken).
- S5 AUROC'un negatif sınıfı test dönemindeki 49 ısınma işlemini içeriyor (`per_scenario_metrics`, `train_golden_test.py:533`) — etiketleri gerçekten 0; bilinçli tasarım, tezde bir cümleyle belirtilebilir.
- `terminal_tx_freq_1d` ve fraud_rate sütunları hâlâ hesaplanıyor ama modele verilmiyor — yorumlarda gerekçeli, bilinçli (CSV meta).

**Kritik bulgu sayısı: 0.** Başlık rakamlarını geçersiz kılan hiçbir şey bulunamadı.

## FAZ 3 — Aksiyon Analizi ✅

Hatırlatma: HER veri değişikliği → simülatör + altın test + ablasyon + community detection komple yeniden koşar (~2 saat makine) + `altin_test_final.md`, ablasyon ve community dokümanlarının yeniden yazılması (+yarım-1 gün insan). Ablasyonun yeniden koşusu ayrıca `FEATURES_FULL`'un script içinde yeniden kurulmasını gerektirir (Y5).

| Aday düzeltme | Geliştirme | Hesaplama | Risk (ne oynar, hangi yönde) | Bilimsel getiri | "Sadece belgele" değerlendirmesi |
|---|---|---|---|---|---|
| **#3 — hijack'e TX_FRAUD==0 filtresi** (+S2/S3 ezmeleri) | ~1 saat (3-4 satır filtre) | TAM yeniden koşu (~2 saat + dokümanlar) | S1/S2 sayıları ~35 artar; S4/S5 işlem kompozisyonu değişir → **S4/S5 delta ±0.02-0.05 her iki yönde oynayabilir**; tüm tablolar yeniden | Düşük: senaryo atfı ~%0,25 temizlenir; sonuç yorumu değişmez | **GÜÇLÜ:** etki ölçüldü (4+4 iz + ~35), fraud/normal etiketi bozulmuyor; yarım paragraf limitation yeterli |
| **#4 — mule reuse'u canlandır** | ~1-2 saat (tasarım kararı gerekir: reuse havuzu izolasyon kuralıyla çelişiyor — ölü olmasının nedeni bu) | TAM yeniden koşu | S5 yapısı kökten değişir (kuryeler kampanyalar arası bağlanır): S5 her iki model için kolaylaşabilir → **S5 delta'sı düşebilir de yükselebilir de**; community S5 coverage 0/14'ten yukarı çıkma ŞANSI (garanti değil) | **Orta:** tek gerçek bilimsel kazanç adayı — spec-veri uyumu + community hikayesi | **YETERLİ:** "v1 verisinde her kampanya ayrık kurye seti kullanır; tekrar-kullanım tasarlandı ancak izolasyon kuralı nedeniyle etkisizdir; bu, community detection'ın kampanyalar-arası bağlantı şansını yapısal olarak sıfırlar" — S5 Coverage=0'ın dürüst açıklamasına dönüşür |
| **#5 — fallback'e üst sınır** | ~15 dk (1 satır) | TAM yeniden koşu | Veride zaten tetiklenmemiş → **sonuçlar değişmez ama koşu zorunlu** (kod-veri tutarlılığı için) | Sıfır (ölçümle kanıtlı) | **KESİN:** 2b tablosu kanıt — "kod hijyeni, veri temiz" |
| **#6 — fillna düzeltmesi** | ~10 dk | TAM yeniden koşu (1 özellik değeri değişir) | 1 train satırı; metrik etkisi ~sıfır ama koşu zorunlu | Sıfıra yakın | **KESİN:** tek satır, test etkisi yok |
| **#1 — degree spike** | Gerçek düzeltme tasarım değişikliği gerektirir (hijack yerine ek satır + degree dengeleme) — günler | TAM yeniden koşu | Senaryo imzasının kendisi değişir; S4 tespit edilebilirliği düşer | Belirsiz | **KESİN:** ablasyon §6 zaten "spike'a bağımlı değiliz" kanıtı veriyor |
| **Y1 — loss anlatımını düzelt** | 0 kod — tez metni (~15 dk) | YOK | Yok | **Yüksek** (dürüst metodoloji) | Tek seçenek zaten belgeleme; kod "düzeltmesi" yeni koşu demek olur ve yasak (sonuç sonrası ayar) |
| **Y2 — transductive beyanı** | 0 kod — tez metni (~30 dk) | YOK | Yok | **Yüksek** | Belgele |
| **Y6 — community doc güncelle** | ~10 dk doc düzenlemesi | YOK | Yok | Orta (tez içi çelişkiyi önler) | Bu zaten belgeleme |
| **Y4 — yanıltıcı yorumlar** | ~10 dk (yalnız yorum satırları; davranış değişmez, koşu GEREKTİRMEZ) | YOK | Yok | Düşük | İsteğe bağlı kozmetik commit |

**Kilit gözlem:** Tek yeniden-koşu turunun anlamlı olabileceği TEK paket #3+#4 birlikte. Ancak (a) kazanç spekülatif (community coverage artabilir → ama S5 delta'sı düşerse başlık rakamı zayıflar), (b) ablasyon zinciri ekstra iş ister, (c) tüm bulgu dokümanları yeniden yazılır, (d) tez yazım takviminden 1-1,5 gün yer. Buna karşılık v1 verisi ölçümlerle doğrulandı ve tüm sayılar tutarlı.

## FAZ 4 — Önerilen Plan ✅

### Karar: TEK YENİDEN-KOŞU HAKKINI KULLANMA — sıfır kod/veri değişikliği, tamamı yazı işi (~1 gün)

Gerekçe: Denetim kritik bulgu çıkarmadı; başlık rakamları artefaktlardan birebir yeniden üretildi; bilinen sorunların tamamının etkisi ölçüldü ve küçük/savunulabilir. Her koşu turu marjinal-spekülatif kazanca karşılık gerçek riske (delta'ların oynaması) ve 1-1,5 gün tez-yazım kaybına mal olur.

**Sıralı aksiyonlar (toplam ~7-8 saat, hepsi teslim öncesi):**

| # | Aksiyon | Süre | Çıktı |
|---|---|---|---|
| 1 | `community_detection_analiz.md`'ye final-rakam notu: başa 3 satırlık güncelleme kutusu + "tezde böyle çerçevele" alıntısını final değerlerle (P@10=%50, verim %50, ARI=−0.0295) revize et (Y6) | 0,5 s | Tez içi çelişki riski sıfırlanır |
| 2 | Tez Metodoloji: gerçek kayıp fonksiyonunu yaz — "senaryo-ağırlıklı CE (S4/S5 fraud ×2); FocalLoss kodda mevcut ancak final koşularda aktif yol değil" (Y1) + XGB/GNN ağırlık asimetrisi beyanı (Y3) | 1-1,5 s | Metodoloji-kod tutarlılığı |
| 3 | Tez Değerlendirme Protokolü: "transductive evaluation" adlandırması + temporal-safe özellikler ile full-graph mesaj iletimi ayrımı; limitation paragrafı (Y2) | 1-1,5 s | En olası jüri sorusu önceden yanıtlanır |
| 4 | Tez "Simülatör Sınırlamaları" bölümü (~1 sayfa): #1 spike (+ablasyon §6 savunması), #3 senaryo ezilmesi (4+4+~35 işlem; fraud/normal etiketi sağlam), #4 mule reuse ölü kodu (S5 Coverage=0/14'ün dürüst açıklaması olarak çerçevele!), #5 üst sınırsız fallback + "ölçülen max 47.01, bant içi" (bu rapora atıf), #6 tek-satır fillna | 2-3 s | Zayıflıklar güce dönüşür: "biliyoruz, ölçtük, etkisi şu" |
| 5 | Savunma S&C sayfası: ablasyon-vs-final varyans cevabı (Y7), S5 negatiflerinde 49 ısınma işlemi (Y8), ablasyonun tarihsel kod durumu (Y5), "±0.005 yalnız aynı-script tekrarları için" netleştirmesi | 1 s | Hazır cevap kartları |
| 6 | `audit_s5_distance.py` + bu raporu commit'le (ölçümlerin kanıtı repo'da kalsın) | 0,25 s | Denetim izi |
| 7 | (Opsiyonel, vakit kalırsa) Yanıltıcı yorum düzeltme commit'i — yalnız yorum satırları, davranış/koşu etkisi yok (Y4) | 0,25 s | Kod-okuyan jüri üyesi için temizlik |

### YapılMAYACAKLAR listesi ve gerekçeleri

| Yapılmayacak | Gerekçe |
|---|---|
| Simülatör düzeltmeleri (#1, #3, #4, #5, #6) + yeniden koşu | Kazanç marjinal/spekülatif; S4/S5 delta'ları her iki yönde oynayabilir; ablasyon + 3 bulgu dokümanı yeniden üretilir; 1-1,5 gün tez yazımından çalar. Tamamı ölçülmüş ve belgelenmiş durumda. |
| Model mimarisi / hiperparametre değişikliği | SABİT KURAL: test sonuçlarına bakıldıktan sonra model ayarlamak metodolojik olarak sakat (test-set tuning). |
| GNN + terminal_fraud_rate (V5) entegrasyonu | 8 Haziran'da kapatıldı; future work kararı dokümante (`v5_kapanis_karar_ve_bulgular.md`). |
| Inductive/temporal GNN'e geçiş (Y2'nin "tam" çözümü) | Günler sürer + tüm sonuçlar geçersizleşir; transductive beyan yeterli ve literatürde standart. |
| FocalLoss'u "düzeltip" yeniden eğitmek | Sonuca bakarak eğitim reçetesi değiştirmek = yukarıdaki sabit kuralın ihlali. Doğru anlatım yeterli. |
| `diag_s2.py` / `check_merge.py` temizliği-arşivlemesi | Sonuçlara etkisi yok; teslim sonrası iş. |

### Başlık rakamlarına beklenen etki

**S4 ΔAUROC = +0.1907 ve S5 ΔAUROC = +0.0664 AYNEN KALIR** — hiçbir koşu yapılmıyor. Bu plan başlık rakamlarını değiştirmez; onların etrafındaki dürüstlük katmanını (limitations + doğru metodoloji anlatımı) tamamlar. Net etki: savunulabilirlik artar, sayılar oynamaz.

### B Planı (yalnızca kullanıcı community hikayesini güçlendirmeyi tez için kritik görürse)

Tek koşu turu = #3 filtre + #4 reuse paketi birlikte: ~1 insan-günü + ~2 saat makine + tüm dokümanların güncellenmesi. Beklenti: S1/S2 sayıları hafif artar; S5 yapısı değişir (delta yönü garanti edilemez); community S5 coverage artma şansı. **Riskli; varsayılan öneri değildir.**

---

## Denetim Özeti

- **Kritik bulgu: 0.** Sayılar artefaktlardan birebir yeniden üretildi; deney zinciri (altın test ↔ ablasyon ↔ community) tutarlı.
- Bilinen 5 sorunun 4'ü düzeltilmemiş ama tamamının etkisi bu denetimde ölçüldü ve küçük; #2 düzeltmesi doğrulandı.
- En önemli yeni risk kod değil, ANLATIM: FocalLoss anlatımı (Y1), transductive beyan (Y2), community dokümanındaki eski rakamlar (Y6).
- Önerilen yol: yeniden-koşu YOK; ~1 günlük yazı/doc işi; kalan 6-7 gün tez yazımına.

*Denetim araçları: `audit_s5_distance.py` (kök dizin, salt-okunur). Yedek: `v1-frozen-results` tag'i + `backups/v1/data/`.*
