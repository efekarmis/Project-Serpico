cd C:\Users\atabe\Projects\Project_Serpico\simulator
python generate_data.py
TERMİNAL ÇIKTISI:
(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\simulator>python generate_data.py
Time to generate customer profiles table: 0.023s
Time to generate terminal profiles table: 0.028s
Time to associate terminals to customers: 0.7s
C:\Users\atabe\Projects\Project_Serpico\simulator\generate_data.py:162: FutureWarning: The behavior of DataFrame concatenation with empty or all-NA entries is deprecated. In a future version, this will no longer exclude empty or all-NA columns when determining the result dtypes. To retain the old behavior, exclude the relevant entries before the concat operation.
  transactions_df=customer_profiles_table.groupby('CUSTOMER_ID').apply(lambda x : generate_transactions_table(x.iloc[0], nb_days=nb_days)).reset_index(drop=True)
C:\Users\atabe\Projects\Project_Serpico\simulator\generate_data.py:162: FutureWarning: DataFrameGroupBy.apply operated on the grouping columns. This behavior is deprecated, and in a future version of pandas the grouping columns will be excluded from the operation. Either pass `include_groups=False` to exclude the groupings or explicitly select the grouping columns after groupby to silence this warning.
  transactions_df=customer_profiles_table.groupby('CUSTOMER_ID').apply(lambda x : generate_transactions_table(x.iloc[0], nb_days=nb_days)).reset_index(drop=True)
Time to generate transactions: 3.8e+01s

============================================================
  FRAUD ENJEKSİYONU BAŞLIYOR (add_frauds_v2)
============================================================

  S1 (Yüksek Tutar):           978 fraud işlem
  S2 (Compromised Terminal):  9,099 fraud işlem
  S3 (Hesap Çalma):           4,604 fraud işlem
  S3 compromised müşteri:       521 (izolasyon havuzu)
  Müşteri-gün indeksi oluşturuluyor...

  S4: Organize çete enjeksiyonu başlıyor...
  S4 tamamlandı: 61 çete, 1097 fraud işlem

  S5: Kurye ağı enjeksiyonu başlıyor...
  S5 tamamlandı: 95 kampanya, 883 fraud, 534 ısınma işlemi

  S4 (Organize Çete):         1,097 fraud işlem
  S5 (Kurye Ağı):               883 fraud + 534 ısınma

  =============================================
  TOPLAM FRAUD: 16,653 / 1,754,689 (0.95%)
  Çete profili: 156 ağ
  =============================================

============================================================
  SAĞLIK KONTROLLERİ
============================================================
  ✅ Tüm kontroller başarılı!

  Fraud Dağılımı:
    S1:    970 fraud /    970 toplam (0.055%)
    S2:  9,072 fraud /  9,072 toplam (0.517%)
    S3:  4,631 fraud /  4,631 toplam (0.264%)
    S4:  1,097 fraud /  1,097 toplam (0.063%)
    S5:    883 fraud /  1,417 toplam (0.050%)
============================================================

Gang profilleri kaydedildi: 156 ağ → ../data/raw/gang_profiles.pkl

Simülasyon tamamlandı!

cd C:\Users\atabe\Projects\Project_Serpico\src\sentinel
python train_golden_test.py
Terminal ÇIKTISI:
(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\simulator>cd C:\Users\atabe\Projects\Project_Serpico\src\sentinel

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

Feature engineering tamamlandı → 14 özellik türetildi.

  Temporal Split:
    Train :  1,237,086  (gün 0-128)
    Val   :    258,406  (gün 129-155)
    Test  :    259,197  (gün 156-182)
Scaler → fit: 1,237,086 train örneği | transform: 1,754,689 toplam örnek
  Ölçeklenen özellik sayısı: 14
Node feature hesaplaması başlıyor (sadece train verisi)...
  Train işlem sayısı: 1,237,086
  ✓ Müşteri özellikleri: 5000 düğüm
  ✓ Terminal özellikleri: 10000 düğüm

Node features tamamlandı → shape: [15000, 5]
  15000 düğüm × 5 özellik

============================================================
  3. XGBOOST BASELINE EĞİTİMİ
============================================================
  Feature boyutu     : 24
  scale_pos_weight   : 106.8  (1,225,605 neg / 11,481 pos)
  Eğitim süresi      : 11.1s
  Genel Test AUROC   : 0.6489
  Genel Test AUPRC   : 0.3000

  Graf yapısı: 15,000 düğüm, 1,754,689 kenar

============================================================
  4. SENTINEL (GNN) EĞİTİMİ  (Full-Graph)
============================================================

  SentinelV2(
  node_proj:  5d → 128d
  GNN:        3 × SAGEConv(128 → 128) + residual
  classifier: 270d → MLP(3-layer) → 2d
  dropout:    0.3
  params:     143,554 total (143,554 trainable)
)
  FocalLoss(gamma=2.0, alpha=[1.0, 104.4])

  Train kenarı     : 1,237,086
  Edge batch boyutu: 65,536  (19 batch/epoch)
  Epochs: 100 | Early Stop Patience: 15
  ───────────────────────────────────────────────────────
  Epoch 001 ★ Loss: 0.3463 | AUPRC: 0.1346 | AUROC: 0.6788
  Epoch 002 ★ Loss: 0.3095 | AUPRC: 0.1738 | AUROC: 0.6895
  Epoch 003 ★ Loss: 0.2953 | AUPRC: 0.2605 | AUROC: 0.6908
  Epoch 004 ★ Loss: 0.2891 | AUPRC: 0.2630 | AUROC: 0.6927
  Epoch 005 ★ Loss: 0.2841 | AUPRC: 0.2848 | AUROC: 0.6952
  Epoch 006 ★ Loss: 0.2822 | AUPRC: 0.2983 | AUROC: 0.7021
  Epoch 007 ★ Loss: 0.2788 | AUPRC: 0.3030 | AUROC: 0.6984
  Epoch 008 ★ Loss: 0.2780 | AUPRC: 0.3057 | AUROC: 0.7015
  Epoch 009 ★ Loss: 0.2761 | AUPRC: 0.3073 | AUROC: 0.7007
  Epoch 010 ★ Loss: 0.2750 | AUPRC: 0.3120 | AUROC: 0.7012
  Epoch 011 ★ Loss: 0.2730 | AUPRC: 0.3155 | AUROC: 0.6996
  Epoch 013 ★ Loss: 0.2716 | AUPRC: 0.3217 | AUROC: 0.7018
  Epoch 015 ★ Loss: 0.2686 | AUPRC: 0.3272 | AUROC: 0.7091
  Epoch 017 ★ Loss: 0.2675 | AUPRC: 0.3316 | AUROC: 0.7027
  Epoch 020 ★ Loss: 0.2646 | AUPRC: 0.3346 | AUROC: 0.7075
  Epoch 025   Loss: 0.2583 | AUPRC: 0.3320 | No imp: 5 | LR: 0.001000
  Epoch 026 ★ Loss: 0.2578 | AUPRC: 0.3430 | AUROC: 0.6958
  Epoch 030   Loss: 0.2522 | AUPRC: 0.3418 | No imp: 4 | LR: 0.001000
  Epoch 035   Loss: 0.2411 | AUPRC: 0.3403 | No imp: 9 | LR: 0.000500
  Epoch 040   Loss: 0.2327 | AUPRC: 0.3388 | No imp: 14 | LR: 0.000250

  ⛔ Early stopping @ epoch 41

  GNN eğitim süresi  : 38.3s (0.6 dk)
  En iyi Val AUPRC   : 0.3430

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
  S1 (Yüksek Tutar)      │     0.7220 │     0.5985 │   -17.1% │     0.9927 │     0.9998 │   130
  S2 (Comp. Terminal)    │     0.0051 │     0.0058 │   +13.7% │     0.4729 │     0.5047 │  1469
  S3 (Hesap Çalma)       │     0.7386 │     0.8409 │   +13.8% │     0.9268 │     0.9655 │   689
  S4 (Organize Çete)     │     0.1933 │     0.2024 │    +4.7% │     0.7039 │     0.8002 │   168
  S5 (Kurye Ağı)         │     0.3718 │     0.3966 │    +6.7% │     0.8158 │     0.8910 │    79
  ──────────────────────────────────────────────────────────────────────────────────────────

  🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
     S4 → GNN 0.8002 vs XGB 0.7039  (Δ = +0.0963)
     S5 → GNN 0.8910 vs XGB 0.8158  (Δ = +0.0752)
████████████████████████████████████████████████████████████████████████████████

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape: [15000, 128]
  ✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır: 259,197

  Toplam süre: 1.2 dakika
  Altın Test tamamlandı! 🎯