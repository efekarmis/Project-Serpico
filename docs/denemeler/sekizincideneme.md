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
  Eğitim süresi      : 33.8s
  Genel Test AUROC   : 0.6487
  Genel Test AUPRC   : 0.3042
  Senaryo ağırlığı: 1,980 S4/S5 kenarına 2x ağırlık

  Graf yapısı: 15,000 düğüm, 1,754,689 kenar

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
  Epoch 001 ★ Loss: 0.3399 | AUPRC: 0.0138 | AUROC: 0.5124
  Epoch 003 ★ Loss: 0.0593 | AUPRC: 0.0172 | AUROC: 0.6123
  Epoch 004 ★ Loss: 0.0569 | AUPRC: 0.0236 | AUROC: 0.6514
  Epoch 005 ★ Loss: 0.0544 | AUPRC: 0.0914 | AUROC: 0.6847
  Epoch 006 ★ Loss: 0.0512 | AUPRC: 0.1855 | AUROC: 0.6952
  Epoch 007 ★ Loss: 0.0486 | AUPRC: 0.2546 | AUROC: 0.6996
  Epoch 008 ★ Loss: 0.0470 | AUPRC: 0.2784 | AUROC: 0.6991
  Epoch 009 ★ Loss: 0.0460 | AUPRC: 0.2807 | AUROC: 0.7000
  Epoch 010 ★ Loss: 0.0452 | AUPRC: 0.2948 | AUROC: 0.7024
  Epoch 011 ★ Loss: 0.0443 | AUPRC: 0.3017 | AUROC: 0.7022
  Epoch 012 ★ Loss: 0.0437 | AUPRC: 0.3106 | AUROC: 0.7093
  Epoch 013 ★ Loss: 0.0431 | AUPRC: 0.3158 | AUROC: 0.7100
  Epoch 014 ★ Loss: 0.0427 | AUPRC: 0.3228 | AUROC: 0.7051
  Epoch 015   Loss: 0.0421 | AUPRC: 0.3171 | No imp: 1 | LR: 0.001000
  Epoch 016 ★ Loss: 0.0416 | AUPRC: 0.3244 | AUROC: 0.7082
  Epoch 018 ★ Loss: 0.0407 | AUPRC: 0.3295 | AUROC: 0.7303
  Epoch 020   Loss: 0.0402 | AUPRC: 0.3259 | No imp: 2 | LR: 0.001000
  Epoch 021 ★ Loss: 0.0397 | AUPRC: 0.3357 | AUROC: 0.7357
  Epoch 022 ★ Loss: 0.0391 | AUPRC: 0.3443 | AUROC: 0.7277
  Epoch 025   Loss: 0.0381 | AUPRC: 0.3430 | No imp: 3 | LR: 0.001000
  Epoch 030   Loss: 0.0355 | AUPRC: 0.3365 | No imp: 8 | LR: 0.000500
  Epoch 035   Loss: 0.0341 | AUPRC: 0.3349 | No imp: 13 | LR: 0.000250
  Epoch 040   Loss: 0.0334 | AUPRC: 0.3341 | No imp: 18 | LR: 0.000125
  Epoch 045   Loss: 0.0328 | AUPRC: 0.3274 | No imp: 23 | LR: 0.000125

  ⛔ Early stopping @ epoch 47

  GNN eğitim süresi  : 305.8s (5.1 dk)
  En iyi Val AUPRC   : 0.3443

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
  S1 (Yüksek Tutar)      │     0.7636 │     0.5829 │   -23.7% │     0.9904 │     0.9995 │   130
  S2 (Comp. Terminal)    │     0.0050 │     0.0065 │   +30.7% │     0.4678 │     0.5009 │  1469
  S3 (Hesap Çalma)       │     0.7508 │     0.8454 │   +12.6% │     0.9347 │     0.9664 │   689
  S4 (Organize Çete)     │     0.2052 │     0.2611 │   +27.2% │     0.7136 │     0.8336 │   168
  S5 (Kurye Ağı)         │     0.4078 │     0.4171 │    +2.3% │     0.8175 │     0.8643 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8336 vs XGB 0.7136  (Δ = +0.1199)
     S5 → GNN 0.8643 vs XGB 0.8175  (Δ = +0.0467)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 7.0 dakika
  Altın Test tamamlandı! 🎯