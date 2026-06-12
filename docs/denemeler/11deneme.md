(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\src\sentinel>python train_golden_test.py

████████████████████████████████████████████████████████████
  PROJECT SERPICO — ALTIN TEST (GOLDEN TEST)
  GNN (Sentinel) vs XGBoost: Senaryo Bazlı Karşılaştırma
████████████████████████████████████████████████████████████
  Cihaz: cuda

============================================================
  1. VERİ YÜKLEME
============================================================
  183 günlük dosya bulundu.
  Toplam işlem   : 1,754,689
  Fraud oranı    : 0.95%
  Senaryolar     : [0, 1, 2, 3, 4, 5]
    S1 fraud: 970
    S2 fraud: 9,072
    S3 fraud: 4,631
    S4 fraud: 1,097
    S5 fraud: 883

============================================================
  2. FEATURE ENGINEERING + TEMPORAL SPLIT
============================================================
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

  Temporal Split:
    Train :  1,237,086  (gün 0-128)
    Val   :    258,406  (gün 129-155)
    Test  :    259,197  (gün 156-182)
Scaler → fit: 1,237,086 train örneği | transform: 1,754,689 toplam örnek
  Ölçeklenen özellik sayısı: 16
Node feature hesaplaması başlıyor (sadece train verisi)...
  Train işlem sayısı: 1,237,086
  ✓ Müşteri özellikleri: 5000 düğüm
  ✓ Terminal özellikleri: 10000 düğüm

Node features tamamlandı → shape: [15000, 5]
  15000 düğüm × 5 özellik

============================================================
  3. XGBOOST BASELINE EĞİTİMİ
============================================================
  Feature boyutu     : 26
  scale_pos_weight   : 106.8  (1,225,605 neg / 11,481 pos)
  Eğitim süresi      : 4.6s
  Genel Test AUROC   : 0.6487
  Genel Test AUPRC   : 0.3042
  Senaryo ağırlığı: 1,980 S4/S5 kenarına 2x ağırlık

  Graf yapısı: 15,000 düğüm, 1,754,689 kenar
  Mesaj iletimi: 3,509,378 çift yönlü kenar (orijinal × 2)

============================================================
  4. SENTINEL (GNN) EĞİTİMİ  (Full-Graph)
============================================================

  SentinelV3(
  node_proj:  5d → 128d
  Layer 1:    SAGEConv(128 → 128) — geniş tarama
  Layer 2:    GATv2Conv(128 → 32×4=128) — edge-aware dikkat
  Layer 3:    GATv2Conv(128 → 32×4=128) — edge-aware derin dikkat
  classifier: 272d → MLP(3-layer) → 2d
  dropout:    0.2
  params:     148,674 total (148,674 trainable)
)
  FocalLoss(gamma=2.0, alpha=[1.0, 104.4])
  Optimizer: AdamW(lr=0.0005, wd=0.01)
  Scheduler: Warmup(10) + CosineWarmRestarts(T0=30, Tmult=2)

  Train kenarı     : 1,237,086
  Edge batch boyutu: 65,536  (19 batch/epoch)
  Epochs: 150 | Early Stop Patience: 50
  ───────────────────────────────────────────────────────
  Epoch 001 ★ Loss: 0.7963 | AUPRC: 0.0124 | AUROC: 0.5140 | LR: 0.000059
  Epoch 002 ★ Loss: 0.7514 | AUPRC: 0.0150 | AUROC: 0.5184 | LR: 0.000108
  Epoch 003   Loss: 0.6293 | AUPRC: 0.0111 | No imp: 1 | LR: 0.000157
  Epoch 004   Loss: 0.4227 | AUPRC: 0.0103 | No imp: 2 | LR: 0.000206
  Epoch 005   Loss: 0.2214 | AUPRC: 0.0108 | No imp: 3 | LR: 0.000255
  Epoch 009 ★ Loss: 0.0621 | AUPRC: 0.0177 | AUROC: 0.6207 | LR: 0.000451
  Epoch 010 ★ Loss: 0.0602 | AUPRC: 0.0213 | AUROC: 0.6476 | LR: 0.000500
  Epoch 011 ★ Loss: 0.0584 | AUPRC: 0.0258 | AUROC: 0.6618 | LR: 0.000499
  Epoch 012 ★ Loss: 0.0569 | AUPRC: 0.0385 | AUROC: 0.6685 | LR: 0.000495
  Epoch 013 ★ Loss: 0.0558 | AUPRC: 0.0756 | AUROC: 0.6780 | LR: 0.000488
  Epoch 014 ★ Loss: 0.0543 | AUPRC: 0.1297 | AUROC: 0.6860 | LR: 0.000479
  Epoch 015 ★ Loss: 0.0528 | AUPRC: 0.1634 | AUROC: 0.6921 | LR: 0.000467
  Epoch 016 ★ Loss: 0.0516 | AUPRC: 0.1971 | AUROC: 0.6954 | LR: 0.000453
  Epoch 017 ★ Loss: 0.0505 | AUPRC: 0.2272 | AUROC: 0.6995 | LR: 0.000437
  Epoch 018 ★ Loss: 0.0495 | AUPRC: 0.2437 | AUROC: 0.7005 | LR: 0.000419
  Epoch 019 ★ Loss: 0.0487 | AUPRC: 0.2590 | AUROC: 0.7035 | LR: 0.000399
  Epoch 020 ★ Loss: 0.0482 | AUPRC: 0.2644 | AUROC: 0.7040 | LR: 0.000378
  Epoch 021 ★ Loss: 0.0476 | AUPRC: 0.2775 | AUROC: 0.7061 | LR: 0.000355
  Epoch 022   Loss: 0.0469 | AUPRC: 0.2750 | No imp: 1 | LR: 0.000331
  Epoch 023 ★ Loss: 0.0467 | AUPRC: 0.2863 | AUROC: 0.7061 | LR: 0.000306
  Epoch 024 ★ Loss: 0.0461 | AUPRC: 0.2962 | AUROC: 0.7069 | LR: 0.000281
  Epoch 025   Loss: 0.0459 | AUPRC: 0.2949 | No imp: 1 | LR: 0.000255
  Epoch 026 ★ Loss: 0.0457 | AUPRC: 0.2976 | AUROC: 0.7091 | LR: 0.000229
  Epoch 027 ★ Loss: 0.0455 | AUPRC: 0.3000 | AUROC: 0.7094 | LR: 0.000204
  Epoch 028 ★ Loss: 0.0454 | AUPRC: 0.3050 | AUROC: 0.7090 | LR: 0.000179
  Epoch 029 ★ Loss: 0.0450 | AUPRC: 0.3056 | AUROC: 0.7109 | LR: 0.000155
  Epoch 030 ★ Loss: 0.0450 | AUPRC: 0.3090 | AUROC: 0.7118 | LR: 0.000133
  Epoch 031   Loss: 0.0449 | AUPRC: 0.3052 | No imp: 1 | LR: 0.000111
  Epoch 032   Loss: 0.0447 | AUPRC: 0.3060 | No imp: 2 | LR: 0.000091
  Epoch 033 ★ Loss: 0.0449 | AUPRC: 0.3091 | AUROC: 0.7138 | LR: 0.000073
  Epoch 034   Loss: 0.0446 | AUPRC: 0.3084 | No imp: 1 | LR: 0.000057
  Epoch 035   Loss: 0.0447 | AUPRC: 0.3089 | No imp: 2 | LR: 0.000043
  Epoch 036 ★ Loss: 0.0447 | AUPRC: 0.3108 | AUROC: 0.7155 | LR: 0.000031
  Epoch 037   Loss: 0.0446 | AUPRC: 0.3103 | No imp: 1 | LR: 0.000022
  Epoch 038 ★ Loss: 0.0444 | AUPRC: 0.3112 | AUROC: 0.7154 | LR: 0.000015
  Epoch 039 ★ Loss: 0.0445 | AUPRC: 0.3119 | AUROC: 0.7154 | LR: 0.000011
  Epoch 040   Loss: 0.0445 | AUPRC: 0.3111 | No imp: 1 | LR: 0.000500
  Epoch 041   Loss: 0.0444 | AUPRC: 0.3099 | No imp: 2 | LR: 0.000500
  Epoch 042 ★ Loss: 0.0440 | AUPRC: 0.3185 | AUROC: 0.7181 | LR: 0.000499
  Epoch 043 ★ Loss: 0.0441 | AUPRC: 0.3186 | AUROC: 0.7227 | LR: 0.000497
  Epoch 044 ★ Loss: 0.0435 | AUPRC: 0.3283 | AUROC: 0.7261 | LR: 0.000495
  Epoch 045   Loss: 0.0433 | AUPRC: 0.3240 | No imp: 1 | LR: 0.000492
  Epoch 046   Loss: 0.0429 | AUPRC: 0.3256 | No imp: 2 | LR: 0.000488
  Epoch 047 ★ Loss: 0.0427 | AUPRC: 0.3298 | AUROC: 0.7371 | LR: 0.000484
  Epoch 048 ★ Loss: 0.0425 | AUPRC: 0.3342 | AUROC: 0.7368 | LR: 0.000479
  Epoch 049 ★ Loss: 0.0422 | AUPRC: 0.3363 | AUROC: 0.7356 | LR: 0.000473
  Epoch 050   Loss: 0.0418 | AUPRC: 0.3312 | No imp: 1 | LR: 0.000467
  Epoch 051   Loss: 0.0417 | AUPRC: 0.3343 | No imp: 2 | LR: 0.000460
  Epoch 052   Loss: 0.0414 | AUPRC: 0.3267 | No imp: 3 | LR: 0.000453
  Epoch 053 ★ Loss: 0.0414 | AUPRC: 0.3370 | AUROC: 0.7431 | LR: 0.000445
  Epoch 054   Loss: 0.0411 | AUPRC: 0.3301 | No imp: 1 | LR: 0.000437
  Epoch 055 ★ Loss: 0.0409 | AUPRC: 0.3388 | AUROC: 0.7394 | LR: 0.000428
  Epoch 056   Loss: 0.0406 | AUPRC: 0.3342 | No imp: 1 | LR: 0.000419
  Epoch 057 ★ Loss: 0.0405 | AUPRC: 0.3394 | AUROC: 0.7422 | LR: 0.000409
  Epoch 058 ★ Loss: 0.0404 | AUPRC: 0.3399 | AUROC: 0.7422 | LR: 0.000399
  Epoch 059   Loss: 0.0400 | AUPRC: 0.3378 | No imp: 1 | LR: 0.000388
  Epoch 060 ★ Loss: 0.0401 | AUPRC: 0.3400 | AUROC: 0.7405 | LR: 0.000378
  Epoch 061   Loss: 0.0398 | AUPRC: 0.3354 | No imp: 1 | LR: 0.000366
  Epoch 062   Loss: 0.0396 | AUPRC: 0.3389 | No imp: 2 | LR: 0.000355
  Epoch 063   Loss: 0.0395 | AUPRC: 0.3345 | No imp: 3 | LR: 0.000343
  Epoch 064 ★ Loss: 0.0392 | AUPRC: 0.3430 | AUROC: 0.7422 | LR: 0.000331
  Epoch 065   Loss: 0.0392 | AUPRC: 0.3287 | No imp: 1 | LR: 0.000318
  Epoch 066   Loss: 0.0390 | AUPRC: 0.3400 | No imp: 2 | LR: 0.000306
  Epoch 067   Loss: 0.0388 | AUPRC: 0.3364 | No imp: 3 | LR: 0.000293
  Epoch 070   Loss: 0.0382 | AUPRC: 0.3378 | No imp: 6 | LR: 0.000255
  Epoch 075   Loss: 0.0378 | AUPRC: 0.3359 | No imp: 11 | LR: 0.000192
  Epoch 080   Loss: 0.0375 | AUPRC: 0.3429 | No imp: 16 | LR: 0.000133
  Epoch 085   Loss: 0.0370 | AUPRC: 0.3329 | No imp: 21 | LR: 0.000082
  Epoch 090   Loss: 0.0367 | AUPRC: 0.3377 | No imp: 26 | LR: 0.000043
  Epoch 095   Loss: 0.0368 | AUPRC: 0.3360 | No imp: 31 | LR: 0.000018
  Epoch 100   Loss: 0.0367 | AUPRC: 0.3377 | No imp: 36 | LR: 0.000500
  Epoch 105 ★ Loss: 0.0362 | AUPRC: 0.3449 | AUROC: 0.7418 | LR: 0.000498
  Epoch 106   Loss: 0.0358 | AUPRC: 0.3120 | No imp: 1 | LR: 0.000497
  Epoch 107   Loss: 0.0356 | AUPRC: 0.3355 | No imp: 2 | LR: 0.000496
  Epoch 108   Loss: 0.0359 | AUPRC: 0.3331 | No imp: 3 | LR: 0.000495
  Epoch 110   Loss: 0.0349 | AUPRC: 0.3328 | No imp: 5 | LR: 0.000492
  Epoch 115   Loss: 0.0340 | AUPRC: 0.3371 | No imp: 10 | LR: 0.000481
  Epoch 120   Loss: 0.0328 | AUPRC: 0.3240 | No imp: 15 | LR: 0.000467
  Epoch 125   Loss: 0.0324 | AUPRC: 0.3390 | No imp: 20 | LR: 0.000449
  Epoch 130   Loss: 0.0315 | AUPRC: 0.3290 | No imp: 25 | LR: 0.000428
  Epoch 135   Loss: 0.0299 | AUPRC: 0.3287 | No imp: 30 | LR: 0.000404
  Epoch 140   Loss: 0.0298 | AUPRC: 0.3320 | No imp: 35 | LR: 0.000378
  Epoch 145   Loss: 0.0289 | AUPRC: 0.3439 | No imp: 40 | LR: 0.000349
  Epoch 150   Loss: 0.0282 | AUPRC: 0.3360 | No imp: 45 | LR: 0.000318

  GNN eğitim süresi  : 1193.2s (19.9 dk)
  En iyi Val AUPRC   : 0.3449

============================================================
  5. FULL-GRAPH INFERENCE + EMBEDDING
============================================================
  ✓ Full-graph inference başarılı (cihaz: cuda)
  Node embeddings    : [15000, 128]
  Test tahminleri    : 259,197

============================================================
  6. SENARYO BAZLI DEĞERLENDİRME
============================================================

████████████████████████████████████████████████████████████████████████████████
  ★ ALTIN TEST SONUÇLARI: XGBoost vs GNN (Sentinel)
████████████████████████████████████████████████████████████████████████████████
  Senaryo                │  XGB AUPRC │  GNN AUPRC │     Lift │  XGB AUROC │  GNN AUROC │     N
  ──────────────────────────────────────────────────────────────────────────────────────────
  S1 (Yüksek Tutar)      │     0.7636 │     0.7189 │    -5.9% │     0.9904 │     0.9995 │   130
  S2 (Comp. Terminal)    │     0.0050 │     0.0059 │   +17.5% │     0.4678 │     0.4884 │  1469
  S3 (Hesap Çalma)       │     0.7508 │     0.8328 │   +10.9% │     0.9347 │     0.9598 │   689
  S4 (Organize Çete)     │     0.2052 │     0.2635 │   +28.4% │     0.7136 │     0.8332 │   168
  S5 (Kurye Ağı)         │     0.4078 │     0.4403 │    +8.0% │     0.8175 │     0.8473 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8332 vs XGB 0.7136  (Δ = +0.1195)
     S5 → GNN 0.8473 vs XGB 0.8175  (Δ = +0.0298)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 20.7 dakika
  Altın Test tamamlandı! 🎯