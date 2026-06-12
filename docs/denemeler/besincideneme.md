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
  Eğitim süresi      : 11.2s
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
  Layer 2:    GATv2Conv(128 → 32×4=128) — seçici dikkat
  Layer 3:    GATv2Conv(128 → 32×4=128) — derin dikkat
  classifier: 272d → MLP(3-layer) → 2d
  dropout:    0.15
  params:     144,578 total (144,578 trainable)
)
  FocalLoss(gamma=2.0, alpha=[1.0, 104.4])

  Train kenarı     : 1,237,086
  Edge batch boyutu: 65,536  (19 batch/epoch)
  Epochs: 150 | Early Stop Patience: 25
  ───────────────────────────────────────────────────────
  Epoch 001 ★ Loss: 0.2862 | AUPRC: 0.0105 | AUROC: 0.5061
  Epoch 002 ★ Loss: 0.0627 | AUPRC: 0.0146 | AUROC: 0.5994
  Epoch 003 ★ Loss: 0.0580 | AUPRC: 0.0179 | AUROC: 0.6241
  Epoch 004 ★ Loss: 0.0557 | AUPRC: 0.0384 | AUROC: 0.6630
  Epoch 005 ★ Loss: 0.0532 | AUPRC: 0.1211 | AUROC: 0.6898
  Epoch 006 ★ Loss: 0.0502 | AUPRC: 0.2104 | AUROC: 0.6965
  Epoch 007 ★ Loss: 0.0483 | AUPRC: 0.2682 | AUROC: 0.6992
  Epoch 008 ★ Loss: 0.0469 | AUPRC: 0.2936 | AUROC: 0.6988
  Epoch 009 ★ Loss: 0.0460 | AUPRC: 0.3131 | AUROC: 0.6992
  Epoch 010 ★ Loss: 0.0452 | AUPRC: 0.3184 | AUROC: 0.7019
  Epoch 011 ★ Loss: 0.0444 | AUPRC: 0.3201 | AUROC: 0.7037
  Epoch 012 ★ Loss: 0.0438 | AUPRC: 0.3253 | AUROC: 0.7054
  Epoch 013 ★ Loss: 0.0434 | AUPRC: 0.3364 | AUROC: 0.7060
  Epoch 015   Loss: 0.0429 | AUPRC: 0.3298 | No imp: 2 | LR: 0.001000
  Epoch 016 ★ Loss: 0.0423 | AUPRC: 0.3371 | AUROC: 0.7087
  Epoch 017 ★ Loss: 0.0421 | AUPRC: 0.3475 | AUROC: 0.7146
  Epoch 020   Loss: 0.0414 | AUPRC: 0.3466 | No imp: 3 | LR: 0.001000
  Epoch 024 ★ Loss: 0.0402 | AUPRC: 0.3496 | AUROC: 0.7196
  Epoch 025   Loss: 0.0400 | AUPRC: 0.3458 | No imp: 1 | LR: 0.000500
  Epoch 030   Loss: 0.0392 | AUPRC: 0.3479 | No imp: 6 | LR: 0.000250
  Epoch 035   Loss: 0.0388 | AUPRC: 0.3443 | No imp: 11 | LR: 0.000250
  Epoch 040   Loss: 0.0385 | AUPRC: 0.3452 | No imp: 16 | LR: 0.000125
  Epoch 045   Loss: 0.0384 | AUPRC: 0.3440 | No imp: 21 | LR: 0.000063

  ⛔ Early stopping @ epoch 49

  GNN eğitim süresi  : 270.1s (4.5 dk)
  En iyi Val AUPRC   : 0.3496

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
  S1 (Yüksek Tutar)      │     0.7636 │     0.6924 │    -9.3% │     0.9904 │     0.9998 │   130
  S2 (Comp. Terminal)    │     0.0050 │     0.0057 │   +13.9% │     0.4678 │     0.4954 │  1469
  S3 (Hesap Çalma)       │     0.7508 │     0.8500 │   +13.2% │     0.9347 │     0.9639 │   689
  S4 (Organize Çete)     │     0.2052 │     0.2495 │   +21.6% │     0.7136 │     0.8258 │   168
  S5 (Kurye Ağı)         │     0.4078 │     0.4386 │    +7.6% │     0.8175 │     0.9038 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8258 vs XGB 0.7136  (Δ = +0.1121)
     S5 → GNN 0.9038 vs XGB 0.8175  (Δ = +0.0863)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 5.5 dakika
  Altın Test tamamlandı! 🎯
