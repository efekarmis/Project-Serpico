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
  Eğitim süresi      : 15.5s
  Genel Test AUROC   : 0.6487
  Genel Test AUPRC   : 0.3042
  Senaryo ağırlığı: 1,980 S4/S5 kenarına 2x ağırlık

  Graf yapısı: 15,000 düğüm, 1,754,689 kenar

============================================================
  4. SENTINEL (GNN) EĞİTİMİ  (Full-Graph)
============================================================

  SentinelV2(
  node_proj:  5d → 128d
  GNN:        3 × SAGEConv(128 → 128) + residual
  classifier: 272d → MLP(3-layer) → 2d
  dropout:    0.15
  params:     143,810 total (143,810 trainable)
)
  FocalLoss(gamma=2.0, alpha=[1.0, 104.4])

  Train kenarı     : 1,237,086
  Edge batch boyutu: 65,536  (19 batch/epoch)
  Epochs: 150 | Early Stop Patience: 25
  ───────────────────────────────────────────────────────
  Epoch 001 ★ Loss: 0.3217 | AUPRC: 0.0101 | AUROC: 0.5100
  Epoch 002 ★ Loss: 0.0670 | AUPRC: 0.0142 | AUROC: 0.5696
  Epoch 003 ★ Loss: 0.0568 | AUPRC: 0.0281 | AUROC: 0.6362
  Epoch 004 ★ Loss: 0.0542 | AUPRC: 0.1070 | AUROC: 0.6746
  Epoch 005 ★ Loss: 0.0511 | AUPRC: 0.1894 | AUROC: 0.6939
  Epoch 006 ★ Loss: 0.0486 | AUPRC: 0.2628 | AUROC: 0.6976
  Epoch 007 ★ Loss: 0.0470 | AUPRC: 0.2887 | AUROC: 0.6999
  Epoch 008 ★ Loss: 0.0462 | AUPRC: 0.3003 | AUROC: 0.7012
  Epoch 009 ★ Loss: 0.0455 | AUPRC: 0.3032 | AUROC: 0.6995
  Epoch 010 ★ Loss: 0.0452 | AUPRC: 0.3147 | AUROC: 0.6994
  Epoch 011 ★ Loss: 0.0447 | AUPRC: 0.3171 | AUROC: 0.7006
  Epoch 013 ★ Loss: 0.0443 | AUPRC: 0.3218 | AUROC: 0.7050
  Epoch 014 ★ Loss: 0.0439 | AUPRC: 0.3266 | AUROC: 0.7057
  Epoch 015 ★ Loss: 0.0436 | AUPRC: 0.3272 | AUROC: 0.7013
  Epoch 016 ★ Loss: 0.0433 | AUPRC: 0.3320 | AUROC: 0.7070
  Epoch 019 ★ Loss: 0.0428 | AUPRC: 0.3337 | AUROC: 0.7076
  Epoch 020 ★ Loss: 0.0423 | AUPRC: 0.3457 | AUROC: 0.7024
  Epoch 023 ★ Loss: 0.0416 | AUPRC: 0.3468 | AUROC: 0.7136
  Epoch 024 ★ Loss: 0.0412 | AUPRC: 0.3492 | AUROC: 0.7173
  Epoch 025   Loss: 0.0410 | AUPRC: 0.3475 | No imp: 1 | LR: 0.001000
  Epoch 026 ★ Loss: 0.0409 | AUPRC: 0.3508 | AUROC: 0.7233
  Epoch 030   Loss: 0.0401 | AUPRC: 0.3426 | No imp: 4 | LR: 0.001000
  Epoch 031 ★ Loss: 0.0399 | AUPRC: 0.3514 | AUROC: 0.7181
  Epoch 033 ★ Loss: 0.0393 | AUPRC: 0.3534 | AUROC: 0.7200
  Epoch 035   Loss: 0.0391 | AUPRC: 0.3376 | No imp: 2 | LR: 0.001000
  Epoch 040   Loss: 0.0380 | AUPRC: 0.3379 | No imp: 7 | LR: 0.000500
  Epoch 045   Loss: 0.0372 | AUPRC: 0.3485 | No imp: 12 | LR: 0.000250
  Epoch 050   Loss: 0.0366 | AUPRC: 0.3443 | No imp: 17 | LR: 0.000250
  Epoch 055   Loss: 0.0362 | AUPRC: 0.3437 | No imp: 22 | LR: 0.000125

  ⛔ Early stopping @ epoch 58

  GNN eğitim süresi  : 62.1s (1.0 dk)
  En iyi Val AUPRC   : 0.3534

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
  S1 (Yüksek Tutar)      │     0.7636 │     0.8402 │   +10.0% │     0.9904 │     0.9999 │   130
  S2 (Comp. Terminal)    │     0.0050 │     0.0056 │   +12.0% │     0.4678 │     0.4772 │  1469
  S3 (Hesap Çalma)       │     0.7508 │     0.8485 │   +13.0% │     0.9347 │     0.9661 │   689
  S4 (Organize Çete)     │     0.2052 │     0.2382 │   +16.0% │     0.7136 │     0.8280 │   168
  S5 (Kurye Ağı)         │     0.4078 │     0.4558 │   +11.8% │     0.8175 │     0.8867 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8280 vs XGB 0.7136  (Δ = +0.1143)
     S5 → GNN 0.8867 vs XGB 0.8175  (Δ = +0.0692)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 2.4 dakika
  Altın Test tamamlandı! 🎯


DIKKAT! BU DENEME ÖNCESİNDE hiddenChannels'ı 256'ya çıkartmıştık.
EDGE BATCH'ı de 16K 'ya indirmiştik. AMA DCP_WATCHDOG_VIOLATION hatası alınca tekrardan 128 ve 65K olarak düzelttik.