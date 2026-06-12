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
  Eğitim süresi      : 13.5s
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
  Epoch 009 ★ Loss: 0.0621 | AUPRC: 0.0176 | AUROC: 0.6208 | LR: 0.000451
  Epoch 010 ★ Loss: 0.0602 | AUPRC: 0.0213 | AUROC: 0.6476 | LR: 0.000500
  Epoch 011 ★ Loss: 0.0584 | AUPRC: 0.0258 | AUROC: 0.6620 | LR: 0.000499
  Epoch 012 ★ Loss: 0.0569 | AUPRC: 0.0385 | AUROC: 0.6685 | LR: 0.000495
  Epoch 013 ★ Loss: 0.0558 | AUPRC: 0.0759 | AUROC: 0.6781 | LR: 0.000488
  Epoch 014 ★ Loss: 0.0543 | AUPRC: 0.1296 | AUROC: 0.6861 | LR: 0.000479
  Epoch 015 ★ Loss: 0.0528 | AUPRC: 0.1633 | AUROC: 0.6918 | LR: 0.000467
  Epoch 016 ★ Loss: 0.0516 | AUPRC: 0.1969 | AUROC: 0.6950 | LR: 0.000453
  Epoch 017 ★ Loss: 0.0505 | AUPRC: 0.2272 | AUROC: 0.6995 | LR: 0.000437
  Epoch 018 ★ Loss: 0.0496 | AUPRC: 0.2444 | AUROC: 0.7003 | LR: 0.000419
  Epoch 019 ★ Loss: 0.0488 | AUPRC: 0.2601 | AUROC: 0.7031 | LR: 0.000399
  Epoch 020 ★ Loss: 0.0482 | AUPRC: 0.2653 | AUROC: 0.7035 | LR: 0.000378
  Epoch 021 ★ Loss: 0.0476 | AUPRC: 0.2772 | AUROC: 0.7055 | LR: 0.000355
  Epoch 022   Loss: 0.0469 | AUPRC: 0.2753 | No imp: 1 | LR: 0.000331
  Epoch 023 ★ Loss: 0.0467 | AUPRC: 0.2850 | AUROC: 0.7063 | LR: 0.000306
  Epoch 024 ★ Loss: 0.0461 | AUPRC: 0.2961 | AUROC: 0.7069 | LR: 0.000281
  Epoch 025   Loss: 0.0459 | AUPRC: 0.2947 | No imp: 1 | LR: 0.000255
  Epoch 026 ★ Loss: 0.0457 | AUPRC: 0.2975 | AUROC: 0.7090 | LR: 0.000229
  Epoch 027 ★ Loss: 0.0455 | AUPRC: 0.2994 | AUROC: 0.7094 | LR: 0.000204
  Epoch 028 ★ Loss: 0.0454 | AUPRC: 0.3053 | AUROC: 0.7090 | LR: 0.000179
  Epoch 029 ★ Loss: 0.0450 | AUPRC: 0.3057 | AUROC: 0.7110 | LR: 0.000155
  Epoch 030 ★ Loss: 0.0450 | AUPRC: 0.3081 | AUROC: 0.7119 | LR: 0.000133
  Epoch 031   Loss: 0.0449 | AUPRC: 0.3059 | No imp: 1 | LR: 0.000111
  Epoch 032   Loss: 0.0447 | AUPRC: 0.3061 | No imp: 2 | LR: 0.000091
  Epoch 033 ★ Loss: 0.0449 | AUPRC: 0.3091 | AUROC: 0.7135 | LR: 0.000073
  Epoch 034   Loss: 0.0446 | AUPRC: 0.3083 | No imp: 1 | LR: 0.000057
  Epoch 035   Loss: 0.0447 | AUPRC: 0.3089 | No imp: 2 | LR: 0.000043
  Epoch 036 ★ Loss: 0.0446 | AUPRC: 0.3107 | AUROC: 0.7154 | LR: 0.000031
  Epoch 037   Loss: 0.0446 | AUPRC: 0.3102 | No imp: 1 | LR: 0.000022
  Epoch 038 ★ Loss: 0.0444 | AUPRC: 0.3111 | AUROC: 0.7153 | LR: 0.000015
  Epoch 039 ★ Loss: 0.0445 | AUPRC: 0.3117 | AUROC: 0.7153 | LR: 0.000011
  Epoch 040   Loss: 0.0445 | AUPRC: 0.3111 | No imp: 1 | LR: 0.000500
  Epoch 041   Loss: 0.0444 | AUPRC: 0.3106 | No imp: 2 | LR: 0.000500
  Epoch 042 ★ Loss: 0.0440 | AUPRC: 0.3178 | AUROC: 0.7179 | LR: 0.000499
  Epoch 043 ★ Loss: 0.0441 | AUPRC: 0.3186 | AUROC: 0.7212 | LR: 0.000497
  Epoch 044 ★ Loss: 0.0436 | AUPRC: 0.3285 | AUROC: 0.7249 | LR: 0.000495
  Epoch 045   Loss: 0.0433 | AUPRC: 0.3218 | No imp: 1 | LR: 0.000492
  Epoch 046   Loss: 0.0429 | AUPRC: 0.3239 | No imp: 2 | LR: 0.000488
  Epoch 047 ★ Loss: 0.0428 | AUPRC: 0.3291 | AUROC: 0.7366 | LR: 0.000484
  Epoch 048 ★ Loss: 0.0425 | AUPRC: 0.3335 | AUROC: 0.7354 | LR: 0.000479
  Epoch 049 ★ Loss: 0.0423 | AUPRC: 0.3351 | AUROC: 0.7347 | LR: 0.000473
  Epoch 050   Loss: 0.0419 | AUPRC: 0.3322 | No imp: 1 | LR: 0.000467
  Epoch 051   Loss: 0.0417 | AUPRC: 0.3343 | No imp: 2 | LR: 0.000460
  Epoch 052   Loss: 0.0415 | AUPRC: 0.3254 | No imp: 3 | LR: 0.000453
  Epoch 053 ★ Loss: 0.0415 | AUPRC: 0.3359 | AUROC: 0.7440 | LR: 0.000445
  Epoch 054   Loss: 0.0412 | AUPRC: 0.3290 | No imp: 1 | LR: 0.000437
  Epoch 055 ★ Loss: 0.0410 | AUPRC: 0.3383 | AUROC: 0.7425 | LR: 0.000428
  Epoch 056   Loss: 0.0407 | AUPRC: 0.3342 | No imp: 1 | LR: 0.000419
  Epoch 057 ★ Loss: 0.0406 | AUPRC: 0.3404 | AUROC: 0.7426 | LR: 0.000409
  Epoch 058   Loss: 0.0405 | AUPRC: 0.3396 | No imp: 1 | LR: 0.000399
  Epoch 059   Loss: 0.0401 | AUPRC: 0.3382 | No imp: 2 | LR: 0.000388
  Epoch 060   Loss: 0.0402 | AUPRC: 0.3390 | No imp: 3 | LR: 0.000378
  Epoch 064 ★ Loss: 0.0393 | AUPRC: 0.3441 | AUROC: 0.7465 | LR: 0.000331
  Epoch 065   Loss: 0.0393 | AUPRC: 0.3294 | No imp: 1 | LR: 0.000318
  Epoch 066   Loss: 0.0391 | AUPRC: 0.3412 | No imp: 2 | LR: 0.000306
  Epoch 067   Loss: 0.0390 | AUPRC: 0.3370 | No imp: 3 | LR: 0.000293
  Epoch 069 ★ Loss: 0.0386 | AUPRC: 0.3445 | AUROC: 0.7478 | LR: 0.000268
  Epoch 070   Loss: 0.0383 | AUPRC: 0.3384 | No imp: 1 | LR: 0.000255
  Epoch 071   Loss: 0.0383 | AUPRC: 0.3395 | No imp: 2 | LR: 0.000242
  Epoch 072   Loss: 0.0382 | AUPRC: 0.3412 | No imp: 3 | LR: 0.000229
  Epoch 075   Loss: 0.0378 | AUPRC: 0.3375 | No imp: 6 | LR: 0.000192
  Epoch 080   Loss: 0.0376 | AUPRC: 0.3441 | No imp: 11 | LR: 0.000133
  Epoch 085   Loss: 0.0371 | AUPRC: 0.3361 | No imp: 16 | LR: 0.000082
  Epoch 090   Loss: 0.0368 | AUPRC: 0.3391 | No imp: 21 | LR: 0.000043
  Epoch 095   Loss: 0.0369 | AUPRC: 0.3377 | No imp: 26 | LR: 0.000018
  Epoch 100   Loss: 0.0369 | AUPRC: 0.3393 | No imp: 31 | LR: 0.000500
  Epoch 105   Loss: 0.0362 | AUPRC: 0.3435 | No imp: 36 | LR: 0.000498
  Epoch 110   Loss: 0.0350 | AUPRC: 0.3331 | No imp: 41 | LR: 0.000492
  Epoch 115   Loss: 0.0340 | AUPRC: 0.3411 | No imp: 46 | LR: 0.000481
  Epoch 119 ★ Loss: 0.0333 | AUPRC: 0.3463 | AUROC: 0.7646 | LR: 0.000470
  Epoch 120   Loss: 0.0329 | AUPRC: 0.3299 | No imp: 1 | LR: 0.000467
  Epoch 121   Loss: 0.0328 | AUPRC: 0.3441 | No imp: 2 | LR: 0.000464
  Epoch 122   Loss: 0.0329 | AUPRC: 0.3335 | No imp: 3 | LR: 0.000460
  Epoch 125   Loss: 0.0324 | AUPRC: 0.3387 | No imp: 6 | LR: 0.000449
  Epoch 130   Loss: 0.0315 | AUPRC: 0.3322 | No imp: 11 | LR: 0.000428
  Epoch 135   Loss: 0.0300 | AUPRC: 0.3283 | No imp: 16 | LR: 0.000404
  Epoch 140   Loss: 0.0297 | AUPRC: 0.3340 | No imp: 21 | LR: 0.000378
  Epoch 145   Loss: 0.0288 | AUPRC: 0.3457 | No imp: 26 | LR: 0.000349
  Epoch 150   Loss: 0.0281 | AUPRC: 0.3347 | No imp: 31 | LR: 0.000318

  GNN eğitim süresi  : 1415.3s (23.6 dk)
  En iyi Val AUPRC   : 0.3463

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
  S1 (Yüksek Tutar)      │     0.7636 │     0.8288 │    +8.5% │     0.9904 │     0.9998 │   130
  S2 (Comp. Terminal)    │     0.0050 │     0.0058 │   +16.7% │     0.4678 │     0.4929 │  1469
  S3 (Hesap Çalma)       │     0.7508 │     0.8264 │   +10.1% │     0.9347 │     0.9626 │   689
  S4 (Organize Çete)     │     0.2052 │     0.2795 │   +36.2% │     0.7136 │     0.8293 │   168
  S5 (Kurye Ağı)         │     0.4078 │     0.4388 │    +7.6% │     0.8175 │     0.8583 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8293 vs XGB 0.7136  (Δ = +0.1156)
     S5 → GNN 0.8583 vs XGB 0.8175  (Δ = +0.0408)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 25.1 dakika
  Altın Test tamamlandı! 🎯
