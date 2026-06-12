(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\src\sentinel>python community_detection.py

████████████████████████████████████████████████████████████
  PROJECT SERPICO — COMMUNITY DETECTION
  Tehdit Ağı Tespiti & Galaksi Haritası
████████████████████████████████████████████████████████████
============================================================
  1. VERİ YÜKLEME
============================================================
  ✓ Embeddings    : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape         : (15000, 128)
  ✓ Predictions   : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır         : 259,197
    Kolonlar      : ['TRANSACTION_ID', 'CUSTOMER_ID', 'TERMINAL_ID', 'TX_FRAUD', 'TX_FRAUD_SCENARIO', 'GANG_ID', 'TX_AMOUNT', 'TX_TIME_DAYS', 'fraud_prob_gnn', 'fraud_prob_xgb']
    Müşteri sayısı: 4,950
    Terminal sayısı: 10,000

============================================================
  2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)
============================================================
  Toplam düğüm       : 14,950
  Ort. şüphe skoru   : 0.0110
  P95 eşiği          : 0.0350
  Şüpheli düğüm (>P95): 748

============================================================
  3. UMAP BOYUT İNDİRGEME
============================================================
  → 128d → 10d (kümeleme)...
    ✓ Shape: (15000, 10)
  → 128d → 2d (görselleştirme)...
    ✓ Shape: (15000, 2)

============================================================
  4. HDBSCAN KÜMELEME
============================================================
  Şüphe eşiği (P90): 0.0202
  Şüpheli düğüm     : 1,494
  Kümeleme boyutu    : (1495, 10)

  Bulunan küme sayısı: 52
  Gürültü düğümleri  : 57
  Kümelenmiş düğüm   : 1,438
  Küme boyutları     : min=3, median=5, max=1159

============================================================
  5. GROUND-TRUTH DOĞRULAMA
============================================================
  Kümelenmiş + Gang üyesi : 49 düğüm
  Adjusted Rand Index : -0.0292
  Gerçek çete sayısı  : 25
  Tespit edilen       : 11 (44%)

  Top-5 Tehdit Ağı:
   Küme │ Boyut │   M/T │  Fraud% │ Saflık │  Gang
  ──────────────────────────────────────────────────
     49 │     4 │   4/0 │ 17.16% │  0.0% │    -1
      6 │     4 │   4/0 │ 15.15% │  0.0% │    -1
      8 │     7 │   6/1 │ 14.91% │  0.0% │    -1
     40 │     4 │   4/0 │ 13.33% │  0.0% │    -1
     14 │     6 │   5/1 │ 13.02% │ 50.0% │  4060

============================================================
  6. GALAKSİ HARİTASI
============================================================
Traceback (most recent call last):
  File "C:\Users\atabe\Projects\Project_Serpico\src\sentinel\community_detection.py", line 628, in <module>
    main()
  File "C:\Users\atabe\Projects\Project_Serpico\src\sentinel\community_detection.py", line 617, in main
    galaxy_df = create_galaxy_map(umap_2d, node_suspicion, cluster_labels)
  File "C:\Users\atabe\Projects\Project_Serpico\src\sentinel\community_detection.py", line 473, in create_galaxy_map
    galaxy_df['umap_x'] = umap_2d[:, 0]
  File "C:\Users\atabe\anaconda3\envs\data_simulator_env\lib\site-packages\pandas\core\frame.py", line 4322, in __setitem__
    self._set_item(key, value)
  File "C:\Users\atabe\anaconda3\envs\data_simulator_env\lib\site-packages\pandas\core\frame.py", line 4535, in _set_item
    value, refs = self._sanitize_column(value)
  File "C:\Users\atabe\anaconda3\envs\data_simulator_env\lib\site-packages\pandas\core\frame.py", line 5288, in _sanitize_column
    com.require_length_match(value, self.index)
  File "C:\Users\atabe\anaconda3\envs\data_simulator_env\lib\site-packages\pandas\core\common.py", line 573, in require_length_match
    raise ValueError(
ValueError: Length of values (15000) does not match length of index (14950)