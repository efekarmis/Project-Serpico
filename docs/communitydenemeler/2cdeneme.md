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
    Müşteri sayısı (graf): 5,000
    Terminal sayısı (graf): 10,000
    Toplam düğüm (embedding): 15,000

============================================================
  2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)
============================================================
  Toplam düğüm       : 15,000
  Aktif düğüm (test) : 14,950
  İşlemsiz düğüm     : 50
  Ort. şüphe skoru   : 0.0110
  P95 eşiği          : 0.0350
  Şüpheli düğüm (>P95): 750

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
  Şüphe eşiği (P90): 0.0201
  Şüpheli düğüm     : 1,500
  Kümeleme boyutu    : (1500, 10)

  Bulunan küme sayısı: 171
  Gürültü düğümleri  : 452
  Kümelenmiş düğüm   : 1,048
  Küme boyutları     : min=3, median=5, max=46

============================================================
  5. GROUND-TRUTH DOĞRULAMA
============================================================
  Kümelenmiş + Gang üyesi : 45 düğüm
  Adjusted Rand Index : -0.0074
  Gerçek çete sayısı  : 25
  Tespit edilen       : 12 (48%)

  Top-5 Tehdit Ağı:
   Küme │ Boyut │   M/T │  Fraud% │ Saflık │  Gang
  ──────────────────────────────────────────────────
     42 │     7 │   7/0 │ 17.33% │  0.0% │    -1
     40 │     3 │   3/0 │ 16.92% │  0.0% │    -1
     14 │     7 │   7/0 │ 14.16% │ 33.3% │  4047
      3 │     3 │   3/0 │ 12.50% │  0.0% │    -1
      5 │     3 │   3/0 │ 11.58% │ 100.0% │  5094

============================================================
  6. GALAKSİ HARİTASI
============================================================
  ✓ Galaksi haritası : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map.html

============================================================
  7. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Threat networks  : C:\Users\atabe\Projects\Project_Serpico\data\processed\threat_networks.json
  ✓ Galaxy map CSV   : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map_2d.csv
  ✓ Cluster summary  : C:\Users\atabe\Projects\Project_Serpico\data\processed\cluster_summary.csv

  Toplam süre: 37.7s (0.6 dk)
  Community Detection tamamlandı! 🎯


(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\src\sentinel>