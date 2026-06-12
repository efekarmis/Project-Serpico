(serpico_main_env) C:\Users\atabe\Projects\Project_Serpico>python simulator/generate_data.py
Time to generate customer profiles table: 0.031s
Time to generate terminal profiles table: 0.023s
Time to associate terminals to customers: 0.8s
C:\Users\atabe\Projects\Project_Serpico\simulator\generate_data.py:162: FutureWarning: The behavior of DataFrame concatenation with empty or all-NA entries is deprecated. In a future version, this will no longer exclude empty or all-NA columns when determining the result dtypes. To retain the old behavior, exclude the relevant entries before the concat operation.
transactions_df=customer_profiles_table.groupby('CUSTOMER_ID').apply(lambda x : generate_transactions_table(x.iloc[0], nb_days=nb_days)).reset_index(drop=True)
C:\Users\atabe\Projects\Project_Serpico\simulator\generate_data.py:162: FutureWarning: DataFrameGroupBy.apply operated on the grouping columns. This behavior is deprecated, and in a future version of pandas the grouping columns will be excluded from the operation. Either pass `include_groups=False` to exclude the groupings or explicitly select the grouping columns after groupby to silence this warning.
transactions_df=customer_profiles_table.groupby('CUSTOMER_ID').apply(lambda x : generate_transactions_table(x.iloc[0], nb_days=nb_days)).reset_index(drop=True)
Time to generate transactions: 5.1e+01s

============================================================
FRAUD ENJEKSİYONU BAŞLIYOR (add_frauds_v2)
============================================================

S1 (Yüksek Tutar): 978 fraud işlem
S2 (Compromised Terminal): 9,099 fraud işlem
S3 (Hesap Çalma): 4,604 fraud işlem
S3 compromised müşteri: 521 (izolasyon havuzu)
Müşteri-gün indeksi oluşturuluyor...

S4: Organize çete enjeksiyonu başlıyor...
S4 tamamlandı: 61 çete, 1097 fraud işlem

S5: Kurye ağı enjeksiyonu başlıyor...
S5 tamamlandı: 95 kampanya, 883 fraud, 534 ısınma işlemi

S4 (Organize Çete): 1,097 fraud işlem
S5 (Kurye Ağı): 883 fraud + 534 ısınma

=============================================
TOPLAM FRAUD: 16,653 / 1,754,689 (0.95%)
Çete profili: 156 ağ
=============================================

============================================================
SAĞLIK KONTROLLERİ
============================================================
✅ Tüm kontroller başarılı!

Fraud Dağılımı:
S1: 970 fraud / 970 toplam (0.055%)
S2: 9,072 fraud / 9,072 toplam (0.517%)
S3: 4,631 fraud / 4,631 toplam (0.264%)
S4: 1,097 fraud / 1,097 toplam (0.063%)
S5: 883 fraud / 1,417 toplam (0.050%)
============================================================

Gang profilleri kaydedildi: 156 ağ → ../data/raw/gang_profiles.pkl

Simülasyon tamamlandı!

(serpico_main_env) C:\Users\atabe\Projects\Project_Serpico>python src/sentinel/train_golden_test.py

████████████████████████████████████████████████████████████
PROJECT SERPICO — ALTIN TEST (GOLDEN TEST)
GNN (Sentinel) vs XGBoost: Senaryo Bazlı Karşılaştırma
████████████████████████████████████████████████████████████
Cihaz: cuda

============================================================

1. # VERİ YÜKLEME
   183 günlük dosya bulundu.
   Toplam işlem : 1,754,689
   Fraud oranı : 0.95%
   Senaryolar : [0, 1, 2, 3, 4, 5]
   S1 fraud: 970
   S2 fraud: 9,072
   S3 fraud: 4,631
   S4 fraud: 1,097
   S5 fraud: 883

============================================================ 2. FEATURE ENGINEERING + TEMPORAL SPLIT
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

Feature engineering tamamlandı → 13 özellik türetildi.

Temporal Split:
Train : 1,237,086 (gün 0-128)
Val : 258,406 (gün 129-155)
Test : 259,197 (gün 156-182)
Scaler → fit: 1,237,086 train örneği | transform: 1,754,689 toplam örnek
Ölçeklenen özellik sayısı: 13
Node feature hesaplaması başlıyor (sadece train verisi)...
Train işlem sayısı: 1,237,086
✓ Müşteri özellikleri: 5000 düğüm
✓ Terminal özellikleri: 10000 düğüm

Node features tamamlandı → shape: [15000, 5]
15000 düğüm × 5 özellik

============================================================ 3. XGBOOST BASELINE EĞİTİMİ
============================================================
Feature boyutu : 23
scale_pos_weight : 106.8 (1,225,605 neg / 11,481 pos)
Eğitim süresi : 19.6s
Genel Test AUROC : 0.6548
Genel Test AUPRC : 0.3007
Senaryo ağırlığı: 1,980 S4/S5 kenarına 2x ağırlık

Graf yapısı: 15,000 düğüm, 1,754,689 kenar
Mesaj iletimi: 3,509,378 çift yönlü kenar (orijinal × 2)

============================================================ 4. SENTINEL (GNN) EĞİTİMİ (Full-Graph)
============================================================

SentinelV3(
node_proj: 5d → 128d
Layer 1: SAGEConv(128 → 128) — geniş tarama
Layer 2: GATv2Conv(128 → 32×4=128) — edge-aware dikkat
Layer 3: GATv2Conv(128 → 32×4=128) — edge-aware derin dikkat
classifier: 269d → MLP(3-layer) → 2d
dropout: 0.2
params: 147,522 total (147,522 trainable)
)
FocalLoss(gamma=2.0, alpha=[1.0, 104.4])
Optimizer: AdamW(lr=0.0005, wd=0.01)
Scheduler: Warmup(10) + CosineWarmRestarts(T0=30, Tmult=2)

Train kenarı : 1,237,086
Edge batch boyutu: 65,536 (19 batch/epoch)
Epochs: 150 | Early Stop Patience: 50
───────────────────────────────────────────────────────
Epoch 001 ★ Loss: 0.8615 | AUPRC: 0.0121 | AUROC: 0.5180 | LR: 0.000059
Epoch 002 ★ Loss: 0.8095 | AUPRC: 0.0144 | AUROC: 0.5337 | LR: 0.000108
Epoch 003 Loss: 0.6759 | AUPRC: 0.0114 | No imp: 1 | LR: 0.000157
Epoch 004 Loss: 0.4527 | AUPRC: 0.0105 | No imp: 2 | LR: 0.000206
Epoch 005 Loss: 0.2373 | AUPRC: 0.0108 | No imp: 3 | LR: 0.000255
Epoch 009 ★ Loss: 0.0624 | AUPRC: 0.0179 | AUROC: 0.6218 | LR: 0.000451
Epoch 010 ★ Loss: 0.0599 | AUPRC: 0.0232 | AUROC: 0.6471 | LR: 0.000500
Epoch 011 ★ Loss: 0.0583 | AUPRC: 0.0343 | AUROC: 0.6648 | LR: 0.000499
Epoch 012 ★ Loss: 0.0569 | AUPRC: 0.0615 | AUROC: 0.6759 | LR: 0.000495
Epoch 013 ★ Loss: 0.0556 | AUPRC: 0.0995 | AUROC: 0.6845 | LR: 0.000488
Epoch 014 ★ Loss: 0.0540 | AUPRC: 0.1526 | AUROC: 0.6941 | LR: 0.000479
Epoch 015 ★ Loss: 0.0524 | AUPRC: 0.1968 | AUROC: 0.7018 | LR: 0.000467
Epoch 016 ★ Loss: 0.0510 | AUPRC: 0.2282 | AUROC: 0.7071 | LR: 0.000453
Epoch 017 ★ Loss: 0.0497 | AUPRC: 0.2481 | AUROC: 0.7055 | LR: 0.000437
Epoch 018 ★ Loss: 0.0487 | AUPRC: 0.2656 | AUROC: 0.7047 | LR: 0.000419
Epoch 019 ★ Loss: 0.0480 | AUPRC: 0.2829 | AUROC: 0.7084 | LR: 0.000399
Epoch 020 ★ Loss: 0.0476 | AUPRC: 0.2894 | AUROC: 0.7073 | LR: 0.000378
Epoch 021 ★ Loss: 0.0471 | AUPRC: 0.2997 | AUROC: 0.7068 | LR: 0.000355
Epoch 022 ★ Loss: 0.0469 | AUPRC: 0.3020 | AUROC: 0.7069 | LR: 0.000331
Epoch 023 ★ Loss: 0.0464 | AUPRC: 0.3082 | AUROC: 0.7082 | LR: 0.000306
Epoch 024 ★ Loss: 0.0462 | AUPRC: 0.3115 | AUROC: 0.7078 | LR: 0.000281
Epoch 025 ★ Loss: 0.0462 | AUPRC: 0.3133 | AUROC: 0.7070 | LR: 0.000255
Epoch 026 ★ Loss: 0.0458 | AUPRC: 0.3135 | AUROC: 0.7094 | LR: 0.000229
Epoch 027 ★ Loss: 0.0457 | AUPRC: 0.3161 | AUROC: 0.7098 | LR: 0.000204
Epoch 028 ★ Loss: 0.0456 | AUPRC: 0.3177 | AUROC: 0.7100 | LR: 0.000179
Epoch 029 ★ Loss: 0.0452 | AUPRC: 0.3183 | AUROC: 0.7113 | LR: 0.000155
Epoch 030 ★ Loss: 0.0451 | AUPRC: 0.3233 | AUROC: 0.7118 | LR: 0.000133
Epoch 031 Loss: 0.0451 | AUPRC: 0.3224 | No imp: 1 | LR: 0.000111
Epoch 032 Loss: 0.0449 | AUPRC: 0.3213 | No imp: 2 | LR: 0.000091
Epoch 033 ★ Loss: 0.0448 | AUPRC: 0.3239 | AUROC: 0.7120 | LR: 0.000073
Epoch 034 Loss: 0.0448 | AUPRC: 0.3237 | No imp: 1 | LR: 0.000057
Epoch 035 ★ Loss: 0.0449 | AUPRC: 0.3241 | AUROC: 0.7117 | LR: 0.000043
Epoch 036 ★ Loss: 0.0447 | AUPRC: 0.3243 | AUROC: 0.7121 | LR: 0.000031
Epoch 037 ★ Loss: 0.0449 | AUPRC: 0.3252 | AUROC: 0.7120 | LR: 0.000022
Epoch 038 Loss: 0.0446 | AUPRC: 0.3246 | No imp: 1 | LR: 0.000015
Epoch 039 Loss: 0.0447 | AUPRC: 0.3252 | No imp: 2 | LR: 0.000011
Epoch 040 Loss: 0.0449 | AUPRC: 0.3247 | No imp: 3 | LR: 0.000500
Epoch 041 ★ Loss: 0.0445 | AUPRC: 0.3274 | AUROC: 0.7118 | LR: 0.000500
Epoch 042 ★ Loss: 0.0443 | AUPRC: 0.3306 | AUROC: 0.7109 | LR: 0.000499
Epoch 043 ★ Loss: 0.0441 | AUPRC: 0.3334 | AUROC: 0.7157 | LR: 0.000497
Epoch 044 ★ Loss: 0.0438 | AUPRC: 0.3367 | AUROC: 0.7194 | LR: 0.000495
Epoch 045 Loss: 0.0436 | AUPRC: 0.3309 | No imp: 1 | LR: 0.000492
Epoch 046 ★ Loss: 0.0433 | AUPRC: 0.3368 | AUROC: 0.7220 | LR: 0.000488
Epoch 047 Loss: 0.0431 | AUPRC: 0.3365 | No imp: 1 | LR: 0.000484
Epoch 048 ★ Loss: 0.0429 | AUPRC: 0.3413 | AUROC: 0.7195 | LR: 0.000479
Epoch 049 Loss: 0.0427 | AUPRC: 0.3363 | No imp: 1 | LR: 0.000473
Epoch 050 Loss: 0.0425 | AUPRC: 0.3390 | No imp: 2 | LR: 0.000467
Epoch 051 Loss: 0.0422 | AUPRC: 0.3381 | No imp: 3 | LR: 0.000460
Epoch 055 Loss: 0.0417 | AUPRC: 0.3375 | No imp: 7 | LR: 0.000428
Epoch 057 ★ Loss: 0.0412 | AUPRC: 0.3413 | AUROC: 0.7243 | LR: 0.000409
Epoch 058 Loss: 0.0410 | AUPRC: 0.3379 | No imp: 1 | LR: 0.000399
Epoch 059 Loss: 0.0408 | AUPRC: 0.3357 | No imp: 2 | LR: 0.000388
Epoch 060 ★ Loss: 0.0409 | AUPRC: 0.3439 | AUROC: 0.7236 | LR: 0.000378
Epoch 061 Loss: 0.0407 | AUPRC: 0.3389 | No imp: 1 | LR: 0.000366
Epoch 062 Loss: 0.0404 | AUPRC: 0.3395 | No imp: 2 | LR: 0.000355
Epoch 063 Loss: 0.0404 | AUPRC: 0.3343 | No imp: 3 | LR: 0.000343
Epoch 064 ★ Loss: 0.0404 | AUPRC: 0.3473 | AUROC: 0.7255 | LR: 0.000331
Epoch 065 Loss: 0.0401 | AUPRC: 0.3326 | No imp: 1 | LR: 0.000318
Epoch 066 Loss: 0.0398 | AUPRC: 0.3416 | No imp: 2 | LR: 0.000306
Epoch 067 Loss: 0.0397 | AUPRC: 0.3373 | No imp: 3 | LR: 0.000293
Epoch 070 Loss: 0.0393 | AUPRC: 0.3386 | No imp: 6 | LR: 0.000255
Epoch 075 Loss: 0.0388 | AUPRC: 0.3400 | No imp: 11 | LR: 0.000192
Epoch 080 Loss: 0.0386 | AUPRC: 0.3431 | No imp: 16 | LR: 0.000133
Epoch 085 Loss: 0.0382 | AUPRC: 0.3406 | No imp: 21 | LR: 0.000082
Epoch 090 Loss: 0.0380 | AUPRC: 0.3419 | No imp: 26 | LR: 0.000043
Epoch 095 Loss: 0.0378 | AUPRC: 0.3409 | No imp: 31 | LR: 0.000018
Epoch 100 Loss: 0.0377 | AUPRC: 0.3406 | No imp: 36 | LR: 0.000500
Epoch 105 ★ Loss: 0.0372 | AUPRC: 0.3480 | AUROC: 0.7391 | LR: 0.000498
Epoch 106 Loss: 0.0370 | AUPRC: 0.3278 | No imp: 1 | LR: 0.000497
Epoch 107 Loss: 0.0368 | AUPRC: 0.3476 | No imp: 2 | LR: 0.000496
Epoch 108 Loss: 0.0366 | AUPRC: 0.3323 | No imp: 3 | LR: 0.000495
Epoch 110 Loss: 0.0362 | AUPRC: 0.3419 | No imp: 5 | LR: 0.000492
Epoch 115 Loss: 0.0351 | AUPRC: 0.3461 | No imp: 10 | LR: 0.000481
Epoch 120 Loss: 0.0343 | AUPRC: 0.3351 | No imp: 15 | LR: 0.000467
Epoch 125 Loss: 0.0332 | AUPRC: 0.3425 | No imp: 20 | LR: 0.000449
Epoch 130 Loss: 0.0321 | AUPRC: 0.3355 | No imp: 25 | LR: 0.000428
Epoch 135 Loss: 0.0317 | AUPRC: 0.3298 | No imp: 30 | LR: 0.000404
Epoch 140 Loss: 0.0308 | AUPRC: 0.3361 | No imp: 35 | LR: 0.000378
Epoch 145 Loss: 0.0299 | AUPRC: 0.3386 | No imp: 40 | LR: 0.000349
Epoch 150 Loss: 0.0293 | AUPRC: 0.3372 | No imp: 45 | LR: 0.000318

GNN eğitim süresi : 2639.3s (44.0 dk)
En iyi Val AUPRC : 0.3480

============================================================ 5. FULL-GRAPH INFERENCE + EMBEDDING
============================================================
✓ Full-graph inference başarılı (cihaz: cuda)
Node embeddings : [15000, 128]
Test tahminleri : 259,197

============================================================ 6. SENARYO BAZLI DEĞERLENDİRME
============================================================

████████████████████████████████████████████████████████████████████████████████
★ ALTIN TEST SONUÇLARI: XGBoost vs GNN (Sentinel)
████████████████████████████████████████████████████████████████████████████████
Senaryo │ XGB AUPRC │ GNN AUPRC │ Lift │ XGB AUROC │ GNN AUROC │ N
──────────────────────────────────────────────────────────────────────────────────────────
S1 (Yüksek Tutar) │ 0.7246 │ 0.7650 │ +5.6% │ 0.9871 │ 0.9996 │ 130
S2 (Comp. Terminal) │ 0.0052 │ 0.0068 │ +31.0% │ 0.4844 │ 0.5335 │ 1469
S3 (Hesap Çalma) │ 0.7569 │ 0.8369 │ +10.6% │ 0.9319 │ 0.9579 │ 689
S4 (Organize Çete) │ 0.1920 │ 0.2353 │ +22.6% │ 0.6812 │ 0.8748 │ 168
S5 (Kurye Ağı) │ 0.3935 │ 0.4398 │ +11.8% │ 0.8028 │ 0.8740 │ 79
──────────────────────────────────────────────────────────────────────────────────────────

🏆 ALTIN TEST: GNN topolojik üstünlüğünü KANITLADI!
S4 → GNN 0.8748 vs XGB 0.6812 (Δ = +0.1936)
S5 → GNN 0.8740 vs XGB 0.8028 (Δ = +0.0712)
████████████████████████████████████████████████████████████████████████████████

============================================================ 7. ÇIKTILAR KAYDEDİLİYOR
============================================================
✓ Node embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
Shape: [15000, 128]
✓ Test predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
Satır: 259,197

Toplam süre: 50.4 dakika
Altın Test tamamlandı! 🎯

(serpico_main_env) C:\Users\atabe\Projects\Project_Serpico>python src/sentinel/community_detection.py

████████████████████████████████████████████████████████████
PROJECT SERPICO — COMMUNITY DETECTION v3
Dual-Track: S4 (Dense) + S5 (Temporal)
████████████████████████████████████████████████████████████
============================================================

1. # VERİ YÜKLEME
   ✓ Embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
   Shape : (15000, 128)
   ✓ Predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
   Satır : 259,197
   Müşteriler : 5,000
   Terminaller : 10,000
   Toplam düğüm : 15,000
   Test dönemi : gün 156-182

============================================================ 2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)
============================================================
Aktif müşteri : 4,950
Ort. şüphe : 0.0084
P95 eşiği : 0.0204
❌ umap-learn yüklü değil. Lütfen: pip install umap-learn

(serpico_main_env) C:\Users\atabe\Projects\Project_Serpico>pip install umap-learn
Collecting umap-learn
Using cached umap_learn-0.5.12-py3-none-any.whl.metadata (24 kB)
Requirement already satisfied: numpy>=1.23 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from umap-learn) (2.1.2)
Requirement already satisfied: scipy>=1.3.1 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from umap-learn) (1.15.3)
Requirement already satisfied: scikit-learn>=1.6 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from umap-learn) (1.7.2)
Collecting numba>=0.51.2 (from umap-learn)
Downloading numba-0.65.1-cp310-cp310-win_amd64.whl.metadata (2.8 kB)
Collecting pynndescent>=0.5 (from umap-learn)
Using cached pynndescent-0.6.0-py3-none-any.whl.metadata (6.9 kB)
Requirement already satisfied: tqdm in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from umap-learn) (4.67.1)
Collecting llvmlite<0.48,>=0.47.0dev0 (from numba>=0.51.2->umap-learn)
Downloading llvmlite-0.47.0-cp310-cp310-win_amd64.whl.metadata (4.9 kB)
Requirement already satisfied: joblib>=0.11 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from pynndescent>=0.5->umap-learn) (1.5.2)
Requirement already satisfied: threadpoolctl>=3.1.0 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from scikit-learn>=1.6->umap-learn) (3.6.0)
Requirement already satisfied: colorama in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from tqdm->umap-learn) (0.4.6)
Using cached umap_learn-0.5.12-py3-none-any.whl (91 kB)
Downloading numba-0.65.1-cp310-cp310-win_amd64.whl (2.7 MB)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.7/2.7 MB 4.5 MB/s 0:00:00
Downloading llvmlite-0.47.0-cp310-cp310-win_amd64.whl (38.1 MB)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 38.1/38.1 MB 5.4 MB/s 0:00:07
Using cached pynndescent-0.6.0-py3-none-any.whl (73 kB)
Installing collected packages: llvmlite, numba, pynndescent, umap-learn
Successfully installed llvmlite-0.47.0 numba-0.65.1 pynndescent-0.6.0 umap-learn-0.5.12

(serpico_main_env) C:\Users\atabe\Projects\Project_Serpico>python src/sentinel/community_detection.py

████████████████████████████████████████████████████████████
PROJECT SERPICO — COMMUNITY DETECTION v3
Dual-Track: S4 (Dense) + S5 (Temporal)
████████████████████████████████████████████████████████████
============================================================

1. # VERİ YÜKLEME
   ✓ Embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
   Shape : (15000, 128)
   ✓ Predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
   Satır : 259,197
   Müşteriler : 5,000
   Terminaller : 10,000
   Toplam düğüm : 15,000
   Test dönemi : gün 156-182

============================================================ 2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)
============================================================
Aktif müşteri : 4,950
Ort. şüphe : 0.0084
P95 eşiği : 0.0204

============================================================ 3. MÜŞTERİ UMAP BOYUT İNDİRGEME
============================================================
Müşteri embeddings: (5000, 128)
→ 128d → 10d (kümeleme)...
✓ Shape: (5000, 10)
→ 128d → 2d (görselleştirme)...
✓ Shape: (5000, 2)

============================================================ 4. TERMİNAL TF-IDF (Hub Explosion Koruması)
============================================================
Aktif terminal : 10,000
IDF aralığı : [4.98, 7.12]
Hub (IDF<1) : 0
Nadir (IDF>5) : 9997
❌ hdbscan yüklü değil. Lütfen: pip install hdbscan

(serpico_main_env) C:\Users\atabe\Projects\Project_Serpico>pip install hdbscan
Collecting hdbscan
Downloading hdbscan-0.8.44-cp310-cp310-win_amd64.whl.metadata (15 kB)
Requirement already satisfied: numpy<3,>=1.20 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from hdbscan) (2.1.2)
Requirement already satisfied: scipy>=1.0 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from hdbscan) (1.15.3)
Requirement already satisfied: scikit-learn>=1.6 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from hdbscan) (1.7.2)
Requirement already satisfied: joblib>=1.0 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from hdbscan) (1.5.2)
Requirement already satisfied: threadpoolctl>=3.1.0 in c:\users\atabe\anaconda3\envs\serpico_main_env\lib\site-packages (from scikit-learn>=1.6->hdbscan) (3.6.0)
Downloading hdbscan-0.8.44-cp310-cp310-win_amd64.whl (2.0 MB)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.0/2.0 MB 5.2 MB/s 0:00:00
Installing collected packages: hdbscan
Successfully installed hdbscan-0.8.44

(serpico_main_env) C:\Users\atabe\Projects\Project_Serpico>python src/sentinel/community_detection.py

████████████████████████████████████████████████████████████
PROJECT SERPICO — COMMUNITY DETECTION v3
Dual-Track: S4 (Dense) + S5 (Temporal)
████████████████████████████████████████████████████████████
============================================================

1. # VERİ YÜKLEME
   ✓ Embeddings : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
   Shape : (15000, 128)
   ✓ Predictions : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
   Satır : 259,197
   Müşteriler : 5,000
   Terminaller : 10,000
   Toplam düğüm : 15,000
   Test dönemi : gün 156-182

============================================================ 2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)
============================================================
Aktif müşteri : 4,950
Ort. şüphe : 0.0084
P95 eşiği : 0.0204

============================================================ 3. MÜŞTERİ UMAP BOYUT İNDİRGEME
============================================================
Müşteri embeddings: (5000, 128)
→ 128d → 10d (kümeleme)...
✓ Shape: (5000, 10)
→ 128d → 2d (görselleştirme)...
✓ Shape: (5000, 2)

============================================================ 4. TERMİNAL TF-IDF (Hub Explosion Koruması)
============================================================
Aktif terminal : 10,000
IDF aralığı : [4.98, 7.12]
Hub (IDF<1) : 0
Nadir (IDF>5) : 9997

============================================================ 5. TRACK A — YOĞUN KÜME TESPİTİ (S4)
============================================================
Şüphe eşiği (P95): 0.0204
Şüpheli müşteri : 250

HDBSCAN sonucu:
Küme sayısı : 35
Kümelenen : 220
Gürültü : 30
Küme boyutları : min=3, median=6, max=16

TF-IDF terminal doğrulama:
S4 (paylaşım var) : 7
Bilinmiyor (yok) : 28

============================================================ 6. TRACK B — ZAMANSAL PATLAMA TESPİTİ (S5)
============================================================
Günlük prob eşiği: 0.0377
Burst müşteri (ham) : 759
Burst müşteri (A hariç): 647
Burst + P90 şüphe : 113

Zamansal bileşen (≥2 üye, ≤20): 2
S5 kampanya adayı : 2

============================================================ 7. TRACK BİRLEŞTİRME
============================================================
Track A kümeleri : 35
Track B kümeleri : 2
Toplam : 37
Toplam müşteri : 224

============================================================ 8. TEHDİT AĞI PROFİLLEME
============================================================

Toplam tehdit ağı: 37

Top-5 Tehdit Ağı:
Küme │ Track │ Tip │ Müş │ Fraud% │ Saflık │ Gang │ Akt
──────────────────────────────────────────────────────────────
10 │ A │ Bilinmiyor │ 6 │ 23.64% │ 0.0% │ -1 │ ✅
14 │ A │ Bilinmiyor │ 3 │ 16.67% │ 0.0% │ -1 │ ✅
18 │ A │ Bilinmiyor │ 7 │ 12.45% │ 14.3% │ 4047 │ ✅
0 │ A │ S4 │ 9 │ 12.35% │ 0.0% │ -1 │ ✅
22 │ A │ Bilinmiyor │ 8 │ 12.31% │ 12.5% │ 4057 │ ✅

============================================================ 9. GROUND-TRUTH DOĞRULAMA
============================================================
Gerçek çete sayısı : 25
S4 çeteleri : 11
S5 kampanyaları : 14

── Coverage (K≥2) ──
Toplam: 1/25 (4.0%)
S4 : 1/11 (9%)
S5 : 0/14 (0%)

── Precision@k ──
Precision@5 : 2/5 (40.0%)
Precision@10 : 6/10 (60.0%)
Precision@20 : 12/20 (60.0%)

── Cluster Purity ──
Gang içeren küme : 17/37
Ort. purity : 17.5%
Medyan purity : 16.7%
%100 saflık : 0
≥%25 saflık : 4

── Actionability ──
Araştırılabilir : 24/37
Gerçek çete içeren : 15/24
İnceleme verimliliği: 62.5%

── ARI (Referans) ──
ARI skoru: -0.0147

── Track Performansı ──
Track A: 17/35 küme çete içeriyor
Track B: 0/2 küme çete içeriyor
⚠️ plotly yüklü değil — görselleştirme atlanacak.

============================================================ 10. GALAKSİ HARİTASI
============================================================
✓ Galaxy map CSV : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map_2d.csv

============================================================ 11. ÇIKTILAR KAYDEDİLİYOR
============================================================
✓ Threat networks : C:\Users\atabe\Projects\Project_Serpico\data\processed\threat_networks.json
Tehdit ağı sayısı: 37
✓ Detection metrics: C:\Users\atabe\Projects\Project_Serpico\data\processed\detection_metrics.json
✓ Cluster summary : C:\Users\atabe\Projects\Project_Serpico\data\processed\cluster_summary.csv

████████████████████████████████████████████████████████████
★ DUAL-TRACK KPI RAPORU
████████████████████████████████████████████████████████████
Coverage (K≥2) : 1/25 (4.0%)
S4 Coverage : 1/11
S5 Coverage : 0/14
Precision@5 : 40.0%
Precision@10 : 60.0%
İnceleme Verimliliği: 15/24 (62.5%)
Track A verim : 17/35
Track B verim : 0/2
ARI (referans) : -0.0147
Süre : 43.4s (0.7 dk)
████████████████████████████████████████████████████████████
Community Detection v3 tamamlandı! 🎯
