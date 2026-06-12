(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\src\sentinel>python community_detection.py

████████████████████████████████████████████████████████████
  PROJECT SERPICO — COMMUNITY DETECTION v2
  Müşteri Kümeleme + 1-Hop Terminal Analizi
████████████████████████████████████████████████████████████
============================================================
  1. VERİ YÜKLEME
============================================================
  ✓ Embeddings    : C:\Users\atabe\Projects\Project_Serpico\data\processed\node_embeddings.pt
    Shape         : (15000, 128)
  ✓ Predictions   : C:\Users\atabe\Projects\Project_Serpico\data\processed\test_predictions.csv
    Satır         : 259,197
    Müşteriler    : 5,000
    Terminaller   : 10,000
    Toplam düğüm  : 15,000

============================================================
  2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)
============================================================
  Müşteri düğüm     : 5,000
  Aktif müşteri     : 4,950
  Ort. şüphe (müş.) : 0.0083
  P95 eşiği (müş.)  : 0.0229
  Terminal düğüm    : 10,000

============================================================
  3. MÜŞTERİ UMAP BOYUT İNDİRGEME
============================================================
  Müşteri embeddings: (5000, 128)
  → 128d → 10d (kümeleme)...
    ✓ Shape: (5000, 10)
  → 128d → 2d (görselleştirme)...
    ✓ Shape: (5000, 2)

============================================================
  4. HDBSCAN KÜMELEME (Şüpheli Müşteriler)
============================================================
  Şüphe eşiği (P90): 0.0141
  Şüpheli müşteri   : 500
  Kümeleme boyutu    : (500, 10)

  Bulunan küme sayısı: 74
  Gürültü müşteri   : 92
  Kümelenmiş müşteri: 408
  Küme boyutları     : min=3, median=4, max=21

============================================================
  5. 1-HOP TERMİNAL ANALİZİ + PROFİLLEME
============================================================
  Toplam tehdit ağı   : 74
  S4 (Organize Çete) : 19
  S5 (Kurye Ağı)     : 51

  Top-5 Tehdit Ağı:
   Küme │    Tip │  Müş │ OrtTrm │  Fraud% │ Saflık │   Gang
  ────────────────────────────────────────────────────────────
      5 │     S5 │    3 │      0 │ 19.05% │  0.0% │     -1
     30 │     S5 │    5 │      0 │ 14.75% │  0.0% │     -1
     47 │     S5 │    3 │      0 │ 11.20% │  0.0% │     -1
     45 │     S5 │    4 │      0 │ 10.73% │  0.0% │     -1
      9 │     S5 │    6 │      0 │ 10.06% │ 50.0% │   4047

============================================================
  6. GROUND-TRUTH DOĞRULAMA
============================================================
  Kümelenmiş müşteri : 408
  Gang üyesi müşteri : 109
  Örtüşen            : 38
  Adjusted Rand Index: -0.0405
  Gerçek çete sayısı : 25
  Tespit edilen      : 13 (52%)

============================================================
  7. GALAKSİ HARİTASI
============================================================
  ✓ Galaksi haritası : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map.html

============================================================
  8. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Threat networks  : C:\Users\atabe\Projects\Project_Serpico\data\processed\threat_networks.json
    Tehdit ağı sayısı: 74
  ✓ Galaxy map CSV   : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map_2d.csv
  ✓ Cluster summary  : C:\Users\atabe\Projects\Project_Serpico\data\processed\cluster_summary.csv

  Toplam süre: 37.2s (0.6 dk)
  Community Detection v2 tamamlandı! 🎯