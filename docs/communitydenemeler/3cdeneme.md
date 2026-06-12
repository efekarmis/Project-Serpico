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
  Ort. şüphe (müş.) : 0.0114
  P95 eşiği (müş.)  : 0.0238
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
  Şüphe eşiği (P90): 0.0165
  Şüpheli müşteri   : 500
  Kümeleme boyutu    : (500, 10)

  Bulunan küme sayısı: 73
  Gürültü müşteri   : 61
  Kümelenmiş müşteri: 439
  Küme boyutları     : min=3, median=5, max=14

============================================================
  5. 1-HOP TERMİNAL ANALİZİ + PROFİLLEME
============================================================
  Toplam tehdit ağı   : 73
  S4 (Organize Çete) : 20
  S5 (Kurye Ağı)     : 50

  Top-5 Tehdit Ağı:
   Küme │    Tip │  Müş │ OrtTrm │  Fraud% │ Saflık │   Gang
  ────────────────────────────────────────────────────────────
     38 │     S5 │    8 │      0 │ 14.94% │  0.0% │     -1
      2 │     S5 │    3 │      0 │ 11.11% │  0.0% │     -1
     11 │     ?? │    3 │      0 │ 10.00% │ 100.0% │   5088
     46 │     S5 │    5 │      0 │ 10.00% │  0.0% │     -1
     23 │     S5 │    4 │      0 │  9.17% │ 100.0% │   5094

============================================================
  6. GROUND-TRUTH DOĞRULAMA
============================================================
  Kümelenmiş müşteri : 439
  Gang üyesi müşteri : 109
  Örtüşen            : 46
  Adjusted Rand Index: 0.0187
  Gerçek çete sayısı : 25
  Tespit edilen      : 14 (56%)

============================================================
  7. GALAKSİ HARİTASI
============================================================
  ✓ Galaksi haritası : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map.html

============================================================
  8. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Threat networks  : C:\Users\atabe\Projects\Project_Serpico\data\processed\threat_networks.json
    Tehdit ağı sayısı: 73
  ✓ Galaxy map CSV   : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map_2d.csv
  ✓ Cluster summary  : C:\Users\atabe\Projects\Project_Serpico\data\processed\cluster_summary.csv

  Toplam süre: 68.0s (1.1 dk)
  Community Detection v2 tamamlandı! 🎯