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
  Eğitim süresi      : 4.7s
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
  dropout:    0.15
  params:     148,674 total (148,674 trainable)
)
  FocalLoss(gamma=2.0, alpha=[1.0, 104.4])

  Train kenarı     : 1,237,086
  Edge batch boyutu: 65,536  (19 batch/epoch)
  Epochs: 150 | Early Stop Patience: 25
  ───────────────────────────────────────────────────────
  Epoch 001 ★ Loss: 0.3417 | AUPRC: 0.0106 | AUROC: 0.5099
  Epoch 002 ★ Loss: 0.0690 | AUPRC: 0.0129 | AUROC: 0.5641
  Epoch 003 ★ Loss: 0.0592 | AUPRC: 0.0181 | AUROC: 0.6169
  Epoch 004 ★ Loss: 0.0567 | AUPRC: 0.0265 | AUROC: 0.6578
  Epoch 005 ★ Loss: 0.0540 | AUPRC: 0.1042 | AUROC: 0.6824
  Epoch 006 ★ Loss: 0.0507 | AUPRC: 0.2023 | AUROC: 0.6952
  Epoch 007 ★ Loss: 0.0483 | AUPRC: 0.2659 | AUROC: 0.6990
  Epoch 008 ★ Loss: 0.0469 | AUPRC: 0.2785 | AUROC: 0.6972
  Epoch 009 ★ Loss: 0.0457 | AUPRC: 0.2863 | AUROC: 0.7016
  Epoch 010 ★ Loss: 0.0450 | AUPRC: 0.3036 | AUROC: 0.7070
  Epoch 011 ★ Loss: 0.0442 | AUPRC: 0.3099 | AUROC: 0.7067
  Epoch 012 ★ Loss: 0.0435 | AUPRC: 0.3247 | AUROC: 0.7150
  Epoch 013 ★ Loss: 0.0428 | AUPRC: 0.3395 | AUROC: 0.7137
  Epoch 015   Loss: 0.0419 | AUPRC: 0.3391 | No imp: 2 | LR: 0.001000
  Epoch 016 ★ Loss: 0.0415 | AUPRC: 0.3409 | AUROC: 0.7167
  Epoch 019 ★ Loss: 0.0402 | AUPRC: 0.3454 | AUROC: 0.7327
  Epoch 020   Loss: 0.0399 | AUPRC: 0.3376 | No imp: 1 | LR: 0.001000
  Epoch 021 ★ Loss: 0.0395 | AUPRC: 0.3490 | AUROC: 0.7309
  Epoch 025   Loss: 0.0376 | AUPRC: 0.3429 | No imp: 4 | LR: 0.001000
  Epoch 030   Loss: 0.0350 | AUPRC: 0.3392 | No imp: 9 | LR: 0.000500
  Epoch 035   Loss: 0.0337 | AUPRC: 0.3361 | No imp: 14 | LR: 0.000250
  Epoch 040   Loss: 0.0329 | AUPRC: 0.3322 | No imp: 19 | LR: 0.000125
  Epoch 045   Loss: 0.0327 | AUPRC: 0.3339 | No imp: 24 | LR: 0.000063

  ⛔ Early stopping @ epoch 46

  GNN eğitim süresi  : 217.4s (3.6 dk)
  En iyi Val AUPRC   : 0.3490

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
  S1 (Yüksek Tutar)      │     0.7636 │     0.7057 │    -7.6% │     0.9904 │     0.9997 │   130
  S2 (Comp. Terminal)    │     0.0050 │     0.0056 │   +13.2% │     0.4678 │     0.4892 │  1469
  S3 (Hesap Çalma)       │     0.7508 │     0.8458 │   +12.7% │     0.9347 │     0.9658 │   689
  S4 (Organize Çete)     │     0.2052 │     0.2945 │   +43.5% │     0.7136 │     0.8573 │   168
  S5 (Kurye Ağı)         │     0.4078 │     0.4283 │    +5.0% │     0.8175 │     0.8684 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8573 vs XGB 0.7136  (Δ = +0.1436)
     S5 → GNN 0.8684 vs XGB 0.8175  (Δ = +0.0508)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 4.5 dakika
  Altın Test tamamlandı! 🎯
