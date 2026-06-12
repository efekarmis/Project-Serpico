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
  Epoch 001 ★ Loss: 0.3399 | AUPRC: 0.0139 | AUROC: 0.5124
  Epoch 003 ★ Loss: 0.0594 | AUPRC: 0.0172 | AUROC: 0.6118
  Epoch 004 ★ Loss: 0.0569 | AUPRC: 0.0237 | AUROC: 0.6507
  Epoch 005 ★ Loss: 0.0544 | AUPRC: 0.0936 | AUROC: 0.6846
  Epoch 006 ★ Loss: 0.0512 | AUPRC: 0.1873 | AUROC: 0.6964
  Epoch 007 ★ Loss: 0.0485 | AUPRC: 0.2530 | AUROC: 0.7001
  Epoch 008 ★ Loss: 0.0470 | AUPRC: 0.2789 | AUROC: 0.7000
  Epoch 009 ★ Loss: 0.0460 | AUPRC: 0.2866 | AUROC: 0.7014
  Epoch 010 ★ Loss: 0.0453 | AUPRC: 0.3039 | AUROC: 0.7024
  Epoch 011 ★ Loss: 0.0445 | AUPRC: 0.3081 | AUROC: 0.7060
  Epoch 012 ★ Loss: 0.0439 | AUPRC: 0.3114 | AUROC: 0.7111
  Epoch 013 ★ Loss: 0.0434 | AUPRC: 0.3154 | AUROC: 0.7131
  Epoch 014 ★ Loss: 0.0430 | AUPRC: 0.3212 | AUROC: 0.7058
  Epoch 015 ★ Loss: 0.0423 | AUPRC: 0.3221 | AUROC: 0.7189
  Epoch 016 ★ Loss: 0.0418 | AUPRC: 0.3265 | AUROC: 0.7137
  Epoch 017 ★ Loss: 0.0413 | AUPRC: 0.3320 | AUROC: 0.7315
  Epoch 019 ★ Loss: 0.0403 | AUPRC: 0.3387 | AUROC: 0.7287
  Epoch 020   Loss: 0.0402 | AUPRC: 0.3261 | No imp: 1 | LR: 0.001000
  Epoch 022 ★ Loss: 0.0390 | AUPRC: 0.3491 | AUROC: 0.7370
  Epoch 025   Loss: 0.0378 | AUPRC: 0.3344 | No imp: 3 | LR: 0.001000
  Epoch 030   Loss: 0.0353 | AUPRC: 0.3371 | No imp: 8 | LR: 0.000500
  Epoch 035   Loss: 0.0339 | AUPRC: 0.3404 | No imp: 13 | LR: 0.000250
  Epoch 040   Loss: 0.0333 | AUPRC: 0.3419 | No imp: 18 | LR: 0.000125
  Epoch 045   Loss: 0.0328 | AUPRC: 0.3366 | No imp: 23 | LR: 0.000125

  ⛔ Early stopping @ epoch 47

  GNN eğitim süresi  : 289.0s (4.8 dk)
  En iyi Val AUPRC   : 0.3491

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
  S1 (Yüksek Tutar)      │     0.7636 │     0.5687 │   -25.5% │     0.9904 │     0.9992 │   130
  S2 (Comp. Terminal)    │     0.0050 │     0.0069 │   +37.8% │     0.4678 │     0.5192 │  1469
  S3 (Hesap Çalma)       │     0.7508 │     0.8396 │   +11.8% │     0.9347 │     0.9644 │   689
  S4 (Organize Çete)     │     0.2052 │     0.3118 │   +51.9% │     0.7136 │     0.8364 │   168
  S5 (Kurye Ağı)         │     0.4078 │     0.4260 │    +4.5% │     0.8175 │     0.8556 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8364 vs XGB 0.7136  (Δ = +0.1228)
     S5 → GNN 0.8556 vs XGB 0.8175  (Δ = +0.0380)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 5.9 dakika
  Altın Test tamamlandı! 🎯
