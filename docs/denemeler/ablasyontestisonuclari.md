████████████████████████████████████████████████████████████
PROJECT SERPICO — ABLASYON TESTİ
Topolojik Özellik İzolasyonu: 3 Konfigürasyon
████████████████████████████████████████████████████████████
Cihaz : cuda
FEATURES_FULL : 16 özellik
FEATURES_CLEAN : 13 özellik
Çıkarılanlar : ['terminal_tx_freq_1d', 'customer_unique_terminals_7d', 'terminal_unique_customers_7d']

[Adım 1] Ham veri yükleniyor...
Yüklendi: 1,754,689 işlem | fraud oranı: 0.95%

[Adım 2] Feature Engineering + Temporal Split...
Feature engineering başlıyor...
✓ Dairesel saat kodlaması tamamlandı
✓ Amount z-score tamamlandı
✓ customer_tx_freq_1d tamamlandı
✓ customer_tx_freq_7d tamamlandı
✓ terminal_tx_freq_1d tamamlandı
✓ terminal_tx_freq_7d tamamlandı
✓ terminal_risk_1d tamamlandı
✓ terminal_risk_7d tamamlandı
✓ customer_avg_amount_7d tamamlandı
✓ amount_to_customer_avg_ratio tamamlandı
✓ is_weekend tamamlandı
✓ customer_unique_terminals_7d tamamlandı
✓ terminal_unique_customers_7d tamamlandı

Feature engineering tamamlandı → 16 özellik türetildi.
Split → train: 1,237,086 | val: 258,406 | test: 259,197
Scaler → fit: 1,237,086 train örneği | transform: 1,754,689 toplam örnek
Ölçeklenen özellik sayısı: 16
Ölçekleme → full: (1754689, 16) | clean: (1754689, 13)
Node feature hesaplaması başlıyor (sadece train verisi)...
Train işlem sayısı: 1,237,086
✓ Müşteri özellikleri: 5000 düğüm
✓ Terminal özellikleri: 10000 düğüm

Node features tamamlandı → shape: [15000, 5]
15000 düğüm × 5 özellik

============================================================
KONFİGÜRASYON A — Baseline (XGB:16 / GNN:16)
============================================================
XGB [A (16-feat)] | 16 edge feat | 3.7s

Graf oluşturuluyor (16-feat)...
Graf → 15,000 düğüm | 1,754,689 kenar | 16 edge feat

GNN [A/B] | edge_feat_dim=16 | cihaz=cuda
Train kenarı: 1,237,086 | 19 batch/epoch
Epoch 001 ★ Val AUPRC=0.0124 | LR=0.000059
Epoch 002 ★ Val AUPRC=0.0150 | LR=0.000108
Epoch 009 ★ Val AUPRC=0.0177 | LR=0.000451
Epoch 010 ★ Val AUPRC=0.0213 | LR=0.000500
Epoch 011 ★ Val AUPRC=0.0258 | LR=0.000499
Epoch 012 ★ Val AUPRC=0.0386 | LR=0.000495
Epoch 013 ★ Val AUPRC=0.0759 | LR=0.000488
Epoch 014 ★ Val AUPRC=0.1308 | LR=0.000479
Epoch 015 ★ Val AUPRC=0.1637 | LR=0.000467
Epoch 016 ★ Val AUPRC=0.1985 | LR=0.000453
Epoch 017 ★ Val AUPRC=0.2275 | LR=0.000437
Epoch 018 ★ Val AUPRC=0.2452 | LR=0.000419
Epoch 019 ★ Val AUPRC=0.2618 | LR=0.000399
Epoch 020 ★ Val AUPRC=0.2681 | LR=0.000378
Epoch 021 ★ Val AUPRC=0.2807 | LR=0.000355
Epoch 023 ★ Val AUPRC=0.2879 | LR=0.000306
Epoch 024 ★ Val AUPRC=0.2976 | LR=0.000281
Epoch 026 ★ Val AUPRC=0.2992 | LR=0.000229
Epoch 027 ★ Val AUPRC=0.3005 | LR=0.000204
Epoch 028 ★ Val AUPRC=0.3066 | LR=0.000179
Epoch 029 ★ Val AUPRC=0.3068 | LR=0.000155
Epoch 030 ★ Val AUPRC=0.3099 | LR=0.000133
Epoch 033 ★ Val AUPRC=0.3101 | LR=0.000073
Epoch 035 ★ Val AUPRC=0.3101 | LR=0.000043
Epoch 036 ★ Val AUPRC=0.3118 | LR=0.000031
Epoch 038 ★ Val AUPRC=0.3123 | LR=0.000015
Epoch 039 ★ Val AUPRC=0.3127 | LR=0.000011
Epoch 040 Val AUPRC=0.3120 | no_improve=1
Epoch 042 ★ Val AUPRC=0.3182 | LR=0.000499
Epoch 043 ★ Val AUPRC=0.3193 | LR=0.000497
Epoch 044 ★ Val AUPRC=0.3271 | LR=0.000495
Epoch 047 ★ Val AUPRC=0.3296 | LR=0.000484
Epoch 048 ★ Val AUPRC=0.3330 | LR=0.000479
Epoch 049 ★ Val AUPRC=0.3345 | LR=0.000473
Epoch 053 ★ Val AUPRC=0.3369 | LR=0.000445
Epoch 055 ★ Val AUPRC=0.3385 | LR=0.000428
Epoch 057 ★ Val AUPRC=0.3418 | LR=0.000409
Epoch 060 Val AUPRC=0.3391 | no_improve=3
Epoch 064 ★ Val AUPRC=0.3451 | LR=0.000331
Epoch 080 ★ Val AUPRC=0.3454 | LR=0.000133
Epoch 100 Val AUPRC=0.3411 | no_improve=20
Epoch 105 ★ Val AUPRC=0.3456 | LR=0.000498
Epoch 119 ★ Val AUPRC=0.3471 | LR=0.000470
Epoch 120 Val AUPRC=0.3333 | no_improve=1
Epoch 140 Val AUPRC=0.3349 | no_improve=21
Epoch 145 ★ Val AUPRC=0.3478 | LR=0.000349
GNN [A/B] | 21.2 dk | best AUPRC=0.3478
[A] Metrikler hesaplandı ✓

============================================================
KONFİGÜRASYON B — Temiz XGBoost (XGB:13 / GNN:16)
============================================================
XGB [B/C (13-feat)] | 13 edge feat | 19.3s
[B] Metrikler hesaplandı ✓

============================================================
KONFİGÜRASYON C — Temiz Karşılaştırma (XGB:13 / GNN:13)
============================================================
Graf oluşturuluyor (13-feat)...
Graf → 15,000 düğüm | 1,754,689 kenar | 13 edge feat

GNN [C] | edge_feat_dim=13 | cihaz=cuda
Train kenarı: 1,237,086 | 19 batch/epoch
Epoch 001 ★ Val AUPRC=0.0100 | LR=0.000059
Epoch 003 ★ Val AUPRC=0.0101 | LR=0.000157
Epoch 004 ★ Val AUPRC=0.0102 | LR=0.000206
Epoch 006 ★ Val AUPRC=0.0116 | LR=0.000304
Epoch 007 ★ Val AUPRC=0.0130 | LR=0.000353
Epoch 008 ★ Val AUPRC=0.0147 | LR=0.000402
Epoch 009 ★ Val AUPRC=0.0178 | LR=0.000451
Epoch 010 ★ Val AUPRC=0.0211 | LR=0.000500
Epoch 011 ★ Val AUPRC=0.0302 | LR=0.000499
Epoch 012 ★ Val AUPRC=0.0520 | LR=0.000495
Epoch 013 ★ Val AUPRC=0.0888 | LR=0.000488
Epoch 014 ★ Val AUPRC=0.1317 | LR=0.000479
Epoch 015 ★ Val AUPRC=0.1830 | LR=0.000467
Epoch 016 ★ Val AUPRC=0.2154 | LR=0.000453
Epoch 017 ★ Val AUPRC=0.2464 | LR=0.000437
Epoch 018 ★ Val AUPRC=0.2666 | LR=0.000419
Epoch 019 ★ Val AUPRC=0.2769 | LR=0.000399
Epoch 020 ★ Val AUPRC=0.2897 | LR=0.000378
Epoch 021 ★ Val AUPRC=0.2898 | LR=0.000355
Epoch 022 ★ Val AUPRC=0.2994 | LR=0.000331
Epoch 023 ★ Val AUPRC=0.3011 | LR=0.000306
Epoch 024 ★ Val AUPRC=0.3045 | LR=0.000281
Epoch 025 ★ Val AUPRC=0.3077 | LR=0.000255
Epoch 026 ★ Val AUPRC=0.3110 | LR=0.000229
Epoch 027 ★ Val AUPRC=0.3130 | LR=0.000204
Epoch 028 ★ Val AUPRC=0.3130 | LR=0.000179
Epoch 029 ★ Val AUPRC=0.3160 | LR=0.000155
Epoch 030 ★ Val AUPRC=0.3192 | LR=0.000133
Epoch 035 ★ Val AUPRC=0.3199 | LR=0.000043
Epoch 036 ★ Val AUPRC=0.3206 | LR=0.000031
Epoch 040 ★ Val AUPRC=0.3209 | LR=0.000500
Epoch 042 ★ Val AUPRC=0.3235 | LR=0.000499
Epoch 043 ★ Val AUPRC=0.3299 | LR=0.000497
Epoch 045 ★ Val AUPRC=0.3301 | LR=0.000492
Epoch 047 ★ Val AUPRC=0.3348 | LR=0.000484
Epoch 053 ★ Val AUPRC=0.3402 | LR=0.000445
Epoch 060 Val AUPRC=0.3315 | no_improve=7
Epoch 067 ★ Val AUPRC=0.3426 | LR=0.000293
Epoch 070 ★ Val AUPRC=0.3427 | LR=0.000255
Epoch 071 ★ Val AUPRC=0.3433 | LR=0.000242
Epoch 080 Val AUPRC=0.3332 | no_improve=9
Epoch 100 Val AUPRC=0.3370 | no_improve=29
Epoch 120 Val AUPRC=0.3350 | no_improve=49
Early stop @ epoch 121
GNN [C] | 17.2 dk | best AUPRC=0.3433
[C] Metrikler hesaplandı ✓

████████████████████████████████████████████████████████████████████████████████████████████████
★ ABLASYON TABLOSU — XGBoost vs GNN (S4 ve S5)
Çıkarılan özellikler: terminal_tx_freq_1d | customer_unique_terminals_7d | terminal_unique_customers_7d
████████████████████████████████████████████████████████████████████████████████████████████████

── S4 (Organize Çete) ──
Konfigürasyon │ XGB AUROC │ GNN AUROC │ ΔAUROC │ XGB AP │ GNN AP │ ΔAP │ N
────────────────────────────────────────────────────────────────────────────────────────────
Baseline (XGB:16 / GNN:16) │ 0.7136 │ 0.8144 │ +0.1007 │ 0.2052 │ 0.2908 │ +0.0855 │ 168
Temiz XGB (XGB:13 / GNN:16) │ 0.6812 │ 0.8144 │ +0.1331 │ 0.1920 │ 0.2908 │ +0.0988 │ 168
Temiz Karş.(XGB:13 / GNN:13) │ 0.6812 │ 0.8533 │ +0.1720 │ 0.1920 │ 0.2413 │ +0.0493 │ 168

── S5 (Kurye Ağı) ──
Konfigürasyon │ XGB AUROC │ GNN AUROC │ ΔAUROC │ XGB AP │ GNN AP │ ΔAP │ N
────────────────────────────────────────────────────────────────────────────────────────────
Baseline (XGB:16 / GNN:16) │ 0.8175 │ 0.8623 │ +0.0447 │ 0.4078 │ 0.4369 │ +0.0291 │ 79
Temiz XGB (XGB:13 / GNN:16) │ 0.8028 │ 0.8623 │ +0.0595 │ 0.3935 │ 0.4369 │ +0.0434 │ 79
Temiz Karş.(XGB:13 / GNN:13) │ 0.8028 │ 0.8801 │ +0.0773 │ 0.3935 │ 0.4287 │ +0.0353 │ 79

────────────────────────────────────────────────────────────────────────────────────────────
Yorum Rehberi:
A → B : XGB metrikleri düşerse → topo özellikler XGBoost'u güçlendiriyordu
A → C : GNN metrikleri düşerse → GNN avantajı edge feature'dan geliyordu
C'de ΔAUROC > 0 → avantaj bipartite mesaj iletiminden geliyor ✓
C'de ΔAUROC ≈ 0 → GNN avantajı tamamen edge feature'dan geliyordu ✗
████████████████████████████████████████████████████████████████████████████████████████████████

Toplam süre: 39.7 dakika
