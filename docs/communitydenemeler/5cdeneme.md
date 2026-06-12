(data_simulator_env) C:\Users\atabe\Projects\Project_Serpico\src\sentinel>python community_detection.py

████████████████████████████████████████████████████████████
  PROJECT SERPICO — COMMUNITY DETECTION v3
  Dual-Track: S4 (Dense) + S5 (Temporal)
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
    Test dönemi   : gün 156-182

============================================================
  2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)
============================================================
  Aktif müşteri    : 4,950
  Ort. şüphe       : 0.0083
  P95 eşiği        : 0.0229

============================================================
  3. MÜŞTERİ UMAP BOYUT İNDİRGEME
============================================================
  Müşteri embeddings: (5000, 128)
  → 128d → 10d (kümeleme)...
    ✓ Shape: (5000, 10)
  → 128d → 2d (görselleştirme)...
    ✓ Shape: (5000, 2)

============================================================
  4. TERMİNAL TF-IDF (Hub Explosion Koruması)
============================================================
  Aktif terminal   : 10,000
  IDF aralığı      : [4.98, 7.12]
  Hub (IDF<1)      : 0
  Nadir (IDF>5)    : 9997

============================================================
  5. TRACK A — YOĞUN KÜME TESPİTİ (S4)
============================================================
  Şüphe eşiği (P95): 0.0229
  Şüpheli müşteri : 250

  HDBSCAN sonucu:
    Küme sayısı    : 36
    Kümelenen      : 216
    Gürültü        : 34
    Küme boyutları : min=3, median=5, max=21

  TF-IDF terminal doğrulama:
    S4 (paylaşım var)  : 10
    Bilinmiyor (yok)   : 26

============================================================
  6. TRACK B — ZAMANSAL PATLAMA TESPİTİ (S5)
============================================================
  Günlük prob eşiği: 0.0530
  Burst müşteri (ham)    : 751
  Burst müşteri (A hariç): 654
  Burst + P90 şüphe      : 110

  Zamansal bileşen (≥2 üye, ≤20): 1
  S5 kampanya adayı     : 1

============================================================
  7. TRACK BİRLEŞTİRME
============================================================
  Track A kümeleri : 36
  Track B kümeleri : 1
  Toplam           : 37
  Toplam müşteri   : 218

============================================================
  8. TEHDİT AĞI PROFİLLEME
============================================================

  Toplam tehdit ağı: 37

  Top-5 Tehdit Ağı:
    Küme │ Track │   Tip │  Müş │  Fraud% │  Saflık │   Gang │ Akt
  ──────────────────────────────────────────────────────────────
      22 │     A │ Bilinmiyor │    7 │  19.70% │   0.0% │     -1 │   ✅
      11 │     A │ Bilinmiyor │    4 │  16.79% │   0.0% │     -1 │   ✅
      18 │     A │ Bilinmiyor │    4 │  14.18% │  25.0% │   5085 │   ✅
      20 │     A │ Bilinmiyor │    3 │  12.83% │   0.0% │     -1 │   ✅
      28 │     A │ Bilinmiyor │    6 │  11.84% │  16.7% │   4047 │   ✅

============================================================
  9. GROUND-TRUTH DOĞRULAMA
============================================================
  Gerçek çete sayısı : 25
    S4 çeteleri      : 11
    S5 kampanyaları  : 14

  ── Coverage (K≥2) ──
  Toplam: 0/25 (0.0%)
    S4   : 0/11 (0%)
    S5   : 0/14 (0%)

  ── Precision@k ──
    Precision@5  : 2/5 (40.0%)
    Precision@10 : 6/10 (60.0%)
    Precision@20 : 13/20 (65.0%)

  ── Cluster Purity ──
  Gang içeren küme   : 20/37
  Ort. purity        : 19.1%
  Medyan purity      : 20.0%
  %100 saflık        : 0
  ≥%25 saflık        : 6

  ── Actionability ──
  Araştırılabilir    : 26/37
  Gerçek çete içeren : 15/26
  İnceleme verimliliği: 57.7%

  ── ARI (Referans) ──
  ARI skoru: -0.0477

  ── Track Performansı ──
  Track A: 20/36 küme çete içeriyor
  Track B: 0/1 küme çete içeriyor

============================================================
  10. GALAKSİ HARİTASI
============================================================
  ✓ Galaxy map CSV : C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map_2d.csv
  ✓ Galaxy map HTML: C:\Users\atabe\Projects\Project_Serpico\data\processed\galaxy_map.html

============================================================
  11. ÇIKTILAR KAYDEDİLİYOR
============================================================
  ✓ Threat networks  : C:\Users\atabe\Projects\Project_Serpico\data\processed\threat_networks.json
    Tehdit ağı sayısı: 37
  ✓ Detection metrics: C:\Users\atabe\Projects\Project_Serpico\data\processed\detection_metrics.json
  ✓ Cluster summary  : C:\Users\atabe\Projects\Project_Serpico\data\processed\cluster_summary.csv

████████████████████████████████████████████████████████████
  ★ DUAL-TRACK KPI RAPORU
████████████████████████████████████████████████████████████
  Coverage (K≥2)      : 0/25 (0.0%)
    S4 Coverage       : 0/11
    S5 Coverage       : 0/14
  Precision@5         : 40.0%
  Precision@10        : 60.0%
  İnceleme Verimliliği: 15/26 (57.7%)
  Track A verim       : 20/36
  Track B verim       : 0/1
  ARI (referans)      : -0.0477
  Süre                : 68.5s (1.1 dk)
████████████████████████████████████████████████████████████
  Community Detection v3 tamamlandı! 🎯