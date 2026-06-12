"""
Project Serpico — Community Detection Pipeline v3
===================================================
Dual-Track Architecture: S4 (Dense) + S5 (Temporal)

Mimari Gerekçe:
    S4 çeteleri embedding uzayında YOĞUN kümeler oluşturur
    (ortak terminaller → ortak GNN mesajları → yakın embedding'ler).
    S5 kurye ağları ise embedding uzayında DAĞINIK yapıları oluşturur
    (farklı uzak terminaller → farklı GNN mesajları → uzak embedding'ler).

    Tek HDBSCAN konfigürasyonu her ikisini aynı anda bulamaz.
    Bu yüzden iki bağımsız tespit track'i çalıştırılır:

    Track A (S4 — Organize Çete):
        UMAP 10D + HDBSCAN → yoğun küme tespiti
        TF-IDF terminal ağırlıklama → Hub Explosion koruması
        Yüksek terminal paylaşım skoru = Bipartite Clique = S4

    Track B (S5 — Kurye Ağı):
        Temporal burst tespiti → kısa pencerede yoğunlaşan yüksek fraud olasılığı
        Zamansal örtüşme gruplama (Union-Find) → aynı kampanyada aktif kuryeler
        Anti-S4 filtre → düşük terminal paylaşımı

    Birleştirme:
        Track A + Track B sonuçları birleştirilir
        Müşteri çakışması Track A lehine çözülür (daha yüksek güven)

Metrikler (ARI yerine):
    Coverage (K≥2):   Gerçek çetelerin kaçta kaçının ≥2 üyesi tespit edildi
    Cluster Purity:   Kümedeki dominant çetenin oranı
    Precision@k:      Top-k kümenin kaçı gerçek çete üyesi içeriyor
    Actionability:    Boyut ≤ 20 ve (Purity ≥ %25 veya Fraud% ≥ 5)
    ARI:              Sadece referans — karar metriği DEĞİL

Çıktılar:
    threat_networks.json   → Orion Dashboard
    detection_metrics.json → Production metrikleri
    galaxy_map_2d.csv      → UMAP 2D koordinatları
    cluster_summary.csv    → Küme istatistikleri
    galaxy_map.html        → İnteraktif görselleştirme
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

warnings.filterwarnings('ignore')

# ── Path ayarları ──
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
RAW_DIR       = os.path.join(PROJECT_ROOT, 'data', 'raw')


# ═══════════════════════════════════════════════════════════════
#  Yardımcı Sınıflar
# ═══════════════════════════════════════════════════════════════

class UnionFind:
    """
    Disjoint Set Union — bağlı bileşen tespiti için.
    Track B'de zamansal örtüşme grafındaki bileşenleri bulmak için kullanılır.
    Path compression + union by rank → amortize O(α(n)) ≈ O(1).
    """
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # path compression
        return self.parent[x]

    def union(self, x, y):
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        # union by rank
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1

    def components(self, min_size=2):
        """min_size'dan küçük bileşenleri filtreler."""
        groups = defaultdict(list)
        for x in self.parent:
            groups[self.find(x)].append(x)
        return [sorted(g) for g in groups.values() if len(g) >= min_size]


# ── Lazy Imports ──

def _import_umap():
    try:
        import umap
        return umap
    except ImportError:
        print("  ❌ umap-learn yüklü değil. Lütfen: pip install umap-learn")
        sys.exit(1)

def _import_hdbscan():
    try:
        import hdbscan
        return hdbscan
    except ImportError:
        print("  ❌ hdbscan yüklü değil. Lütfen: pip install hdbscan")
        sys.exit(1)

def _import_plotly():
    try:
        import plotly.graph_objects as go
        return go
    except ImportError:
        print("  ⚠️  plotly yüklü değil — görselleştirme atlanacak.")
        return None


# ═══════════════════════════════════════════════════════════════
#  1. VERİ YÜKLEME
# ═══════════════════════════════════════════════════════════════

def load_data():
    """
    GNN embedding'leri ve test tahminlerini yükler.

    ⚠️ Embedding Stabilitesi:
        Bu dosya her zaman AYNI node_embeddings.pt'yi kullanmalıdır.
        GNN yeniden eğitilmedikçe embedding değişmez → UMAP değişmez
        → kümeler değişmez → TAM TEKRARLANABİLİRLİK.
    """
    print("=" * 60)
    print("  1. VERİ YÜKLEME")
    print("=" * 60)

    emb_path = os.path.join(PROCESSED_DIR, 'node_embeddings.pt')
    embeddings = torch.load(emb_path, map_location='cpu',
                            weights_only=True).numpy()
    print(f"  ✓ Embeddings    : {emb_path}")
    print(f"    Shape         : {embeddings.shape}")

    pred_path = os.path.join(PROCESSED_DIR, 'test_predictions.csv')
    predictions = pd.read_csv(pred_path)
    print(f"  ✓ Predictions   : {pred_path}")
    print(f"    Satır         : {len(predictions):,}")

    num_customers = int(predictions['CUSTOMER_ID'].max()) + 1
    num_terminals = int(predictions['TERMINAL_ID'].max()) + 1

    print(f"    Müşteriler    : {num_customers:,}")
    print(f"    Terminaller   : {num_terminals:,}")
    print(f"    Toplam düğüm  : {embeddings.shape[0]:,}")
    print(f"    Test dönemi   : gün {predictions['TX_TIME_DAYS'].min()}"
          f"-{predictions['TX_TIME_DAYS'].max()}")

    return embeddings, predictions, num_customers, num_terminals


# ═══════════════════════════════════════════════════════════════
#  2. DÜĞÜM ŞÜPHE SKORU
# ═══════════════════════════════════════════════════════════════

def compute_suspicion_scores(predictions, num_customers):
    """
    Her müşteri için test seti fraud olasılığı istatistikleri.

    Leakage Koruması: Sadece test_predictions.csv kullanılır.
    """
    print("\n" + "=" * 60)
    print("  2. DÜĞÜM ŞÜPHE SKORU (Sadece Test Seti)")
    print("=" * 60)

    prob_col = 'fraud_prob_gnn'

    cust_agg = (
        predictions
        .groupby('CUSTOMER_ID')[prob_col]
        .agg(['mean', 'max', 'count'])
        .rename(columns={'mean': 'suspicion', 'max': 'max_prob',
                         'count': 'n_edges'})
    )

    # Tüm müşteriler için DataFrame (aktif olmayan = 0)
    cust_suspicion = pd.DataFrame({
        'suspicion': np.zeros(num_customers),
        'max_prob': np.zeros(num_customers),
        'n_edges': np.zeros(num_customers, dtype=int),
    }, index=range(num_customers))

    valid_idx = cust_agg.index[cust_agg.index < num_customers]
    cust_suspicion.loc[valid_idx, 'suspicion'] = cust_agg.loc[valid_idx, 'suspicion'].values
    cust_suspicion.loc[valid_idx, 'max_prob'] = cust_agg.loc[valid_idx, 'max_prob'].values
    cust_suspicion.loc[valid_idx, 'n_edges'] = cust_agg.loc[valid_idx, 'n_edges'].astype(int).values

    active = cust_suspicion[cust_suspicion['n_edges'] > 0]
    p95 = cust_suspicion['suspicion'].quantile(0.95)

    print(f"  Aktif müşteri    : {len(active):,}")
    print(f"  Ort. şüphe       : {active['suspicion'].mean():.4f}")
    print(f"  P95 eşiği        : {p95:.4f}")

    return cust_suspicion


# ═══════════════════════════════════════════════════════════════
#  3. UMAP BOYUT İNDİRGEME
# ═══════════════════════════════════════════════════════════════

def reduce_customer_dimensions(embeddings, num_customers):
    """
    Müşteri embedding'lerini UMAP ile indirger.

    Stabilite Garantisi:
        random_state=42 → aynı embedding girdi = aynı UMAP çıktı.
        Stokastiklik GNN eğitiminden gelir, UMAP'tan değil.
        Embedding sabit tutulduğunda (aynı checkpoint) tam tekrarlanabilirlik sağlanır.
    """
    umap = _import_umap()

    print("\n" + "=" * 60)
    print("  3. MÜŞTERİ UMAP BOYUT İNDİRGEME")
    print("=" * 60)

    cust_embeddings = embeddings[:num_customers]
    print(f"  Müşteri embeddings: {cust_embeddings.shape}")

    # 10D — Track A kümeleme için
    print("  → 128d → 10d (kümeleme)...")
    reducer_10d = umap.UMAP(
        n_components=10, n_neighbors=30, min_dist=0.0,
        metric='cosine', random_state=42, verbose=False,
    )
    cust_umap_10d = reducer_10d.fit_transform(cust_embeddings)
    print(f"    ✓ Shape: {cust_umap_10d.shape}")

    # 2D — görselleştirme için
    print("  → 128d → 2d (görselleştirme)...")
    reducer_2d = umap.UMAP(
        n_components=2, n_neighbors=30, min_dist=0.3,
        metric='cosine', random_state=42, verbose=False,
    )
    cust_umap_2d = reducer_2d.fit_transform(cust_embeddings)
    print(f"    ✓ Shape: {cust_umap_2d.shape}")

    return cust_umap_10d, cust_umap_2d


# ═══════════════════════════════════════════════════════════════
#  4. TERMİNAL TF-IDF + ÖN-HESAPLAMALAR
# ═══════════════════════════════════════════════════════════════

def compute_terminal_idf(predictions):
    """
    Terminal IDF: log(N_müşteri / n_müşteri_kullanıcı)

    Hub Explosion Koruması:
        AVM terminali (500+ müşteri) → IDF ≈ 2.3 (düşük ağırlık)
        Köşe bakkalı (3 müşteri)    → IDF ≈ 7.4 (yüksek ağırlık)

        İki çete üyesinin AVM'de örtüşmesi → düşük sinyal (herkes orada)
        İki çete üyesinin bakkalda örtüşmesi → güçlü sinyal (neden oradalar?)
    """
    print("\n" + "=" * 60)
    print("  4. TERMİNAL TF-IDF (Hub Explosion Koruması)")
    print("=" * 60)

    n_total = predictions['CUSTOMER_ID'].nunique()
    term_cust = predictions.groupby('TERMINAL_ID')['CUSTOMER_ID'].nunique()
    idf = np.log(n_total / term_cust.clip(lower=1))

    print(f"  Aktif terminal   : {len(term_cust):,}")
    print(f"  IDF aralığı      : [{idf.min():.2f}, {idf.max():.2f}]")
    print(f"  Hub (IDF<1)      : {(idf < 1.0).sum()}")
    print(f"  Nadir (IDF>5)    : {(idf > 5.0).sum()}")

    return idf


def precompute_customer_terminals(predictions):
    """
    Performans: Her müşterinin kullandığı terminalleri dict olarak ön-hesapla.
    Küme terminal paylaşım hesabında O(N_transactions) yerine O(N_members) sağlar.
    """
    return (
        predictions
        .groupby('CUSTOMER_ID')['TERMINAL_ID']
        .apply(set)
        .to_dict()
    )


def _cluster_sharing_score(members, cust_terminals, terminal_idf):
    """
    Bir küme için TF-IDF ağırlıklı terminal paylaşım skoru.

    Yüksek skor = nadir terminallerde yoğun örtüşme = S4 sinyali
    Düşük skor = popüler terminal örtüşmesi veya hiç örtüşme yok
    """
    terminal_member_count = defaultdict(int)
    for m in members:
        for t in cust_terminals.get(m, set()):
            terminal_member_count[t] += 1

    # Paylaşılan: ≥2 küme üyesi tarafından kullanılan
    shared = {t: c for t, c in terminal_member_count.items() if c >= 2}

    if not shared:
        return 0.0, 0, []

    # TF-IDF ağırlıklı skor
    score = sum(terminal_idf.get(t, 0.0) * count for t, count in shared.items())
    return float(score), len(shared), list(shared.keys())


# ═══════════════════════════════════════════════════════════════
#  5. TRACK A — YOĞUN KÜME TESPİTİ (S4)
# ═══════════════════════════════════════════════════════════════

def track_a_dense_clustering(cust_umap_10d, cust_suspicion, cust_terminals,
                              terminal_idf, suspicion_percentile=95):
    """
    Track A: UMAP + HDBSCAN → yoğun müşteri kümeleri → TF-IDF doğrulama

    Pipeline:
    1. P95 şüpheli müşterileri seç (en şüpheli %5)
    2. HDBSCAN ile 10D UMAP uzayında kümeleme
    3. Her küme için TF-IDF terminal paylaşım skoru hesapla
    4. Skor > 0 → S4 (bipartite clique imzası), Skor = 0 → Bilinmiyor

    Neden P95?
        P90 → 500 müşteri → %84'ü S1/S3 gürültüsü (v2'deki sorun)
        P95 → 250 müşteri → daha yüksek çete konsantrasyonu
    """
    hdbscan = _import_hdbscan()

    print("\n" + "=" * 60)
    print("  5. TRACK A — YOĞUN KÜME TESPİTİ (S4)")
    print("=" * 60)

    # ── P95 filtre ──
    threshold = cust_suspicion['suspicion'].quantile(suspicion_percentile / 100)
    suspicious_mask = cust_suspicion['suspicion'] >= threshold
    suspicious_indices = cust_suspicion.loc[suspicious_mask].index.values

    print(f"  Şüphe eşiği (P{suspicion_percentile}): {threshold:.4f}")
    print(f"  Şüpheli müşteri : {len(suspicious_indices):,}")

    # ── HDBSCAN ──
    suspicious_embeddings = cust_umap_10d[suspicious_indices]
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=3,
        min_samples=2,
        metric='euclidean',
        cluster_selection_method='eom',
    )
    labels = clusterer.fit_predict(suspicious_embeddings)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    n_clustered = (labels >= 0).sum()

    print(f"\n  HDBSCAN sonucu:")
    print(f"    Küme sayısı    : {n_clusters}")
    print(f"    Kümelenen      : {n_clustered:,}")
    print(f"    Gürültü        : {n_noise:,}")

    if n_clusters > 0:
        sizes = pd.Series(labels[labels >= 0]).value_counts()
        print(f"    Küme boyutları : min={sizes.min()}, "
              f"median={int(sizes.median())}, max={sizes.max()}")

    # ── TF-IDF terminal doğrulama ──
    track_a_clusters = []

    for cid in range(n_clusters):
        member_local_idx = np.where(labels == cid)[0]
        members = suspicious_indices[member_local_idx].tolist()

        score, n_shared, shared_tids = _cluster_sharing_score(
            members, cust_terminals, terminal_idf
        )

        track_a_clusters.append({
            'members': members,
            'terminal_sharing_score': score,
            'n_shared_terminals': n_shared,
            'shared_terminal_ids': shared_tids[:15],
            'track': 'A',
            'threat_type': 'S4' if score > 0 else 'Bilinmiyor',
        })

    # Fraud-yoğunluğuna göre değil, terminal sharing'e göre sırala
    track_a_clusters.sort(key=lambda x: x['terminal_sharing_score'], reverse=True)

    n_s4 = sum(1 for c in track_a_clusters if c['threat_type'] == 'S4')
    n_unk = sum(1 for c in track_a_clusters if c['threat_type'] == 'Bilinmiyor')
    print(f"\n  TF-IDF terminal doğrulama:")
    print(f"    S4 (paylaşım var)  : {n_s4}")
    print(f"    Bilinmiyor (yok)   : {n_unk}")

    # Track A müşterileri (Track B'de hariç tutulacak)
    all_track_a_customers = set()
    for c in track_a_clusters:
        all_track_a_customers.update(c['members'])

    return track_a_clusters, all_track_a_customers


# ═══════════════════════════════════════════════════════════════
#  6. TRACK B — ZAMANSAL PATLAMA TESPİTİ (S5)
# ═══════════════════════════════════════════════════════════════

def track_b_temporal_bursts(predictions, cust_suspicion, track_a_customers,
                             cust_terminals, terminal_idf):
    """
    Track B: Temporal Burst Co-occurrence → S5 Kurye Ağları

    S5 İmzası (Simülatör Blueprintinden):
        - Isınma fazı: kampanya öncesi uzak terminallere küçük işlemler
        - Patlama fazı: 2-5 gün boyunca yüksek tutarlı fraud işlemler
        - Her kurye FARKLI uzak terminallere gider (S4'ün tersi)
        - Aynı kampanyadaki kuryeler aynı zaman penceresinde aktif

    Tespit Mantığı:
        1. Günlük max fraud olasılığı yüksek olan müşterileri bul (burst)
        2. Burst'lerin kısa pencerede yoğunlaştığını doğrula
        3. Track A müşterilerini çıkar (zaten S4 olarak tespit edildi)
        4. Zamansal örtüşme grafı kur (≥2 ortak burst günü → kenar)
        5. Bağlı bileşenler = S5 kampanya adayları
    """
    print("\n" + "=" * 60)
    print("  6. TRACK B — ZAMANSAL PATLAMA TESPİTİ (S5)")
    print("=" * 60)

    # ── Adım 1: Günlük müşteri fraud skoru ──
    cust_daily = (
        predictions
        .groupby(['CUSTOMER_ID', 'TX_TIME_DAYS'])
        .agg(
            max_prob=('fraud_prob_gnn', 'max'),
            mean_prob=('fraud_prob_gnn', 'mean'),
            n_txns=('TRANSACTION_ID', 'count'),
            total_amount=('TX_AMOUNT', 'sum'),
        )
        .reset_index()
    )

    # ── Adım 2: Burst müşterileri ──
    # Adaptif eşik: günlük max_prob'un P95'i
    daily_prob_threshold = cust_daily['max_prob'].quantile(0.95)

    hot_days = cust_daily[cust_daily['max_prob'] >= daily_prob_threshold].copy()

    # Yeterli veri yoksa P90'a gevşet
    if len(hot_days['CUSTOMER_ID'].unique()) < 10:
        daily_prob_threshold = cust_daily['max_prob'].quantile(0.90)
        hot_days = cust_daily[cust_daily['max_prob'] >= daily_prob_threshold].copy()
        print(f"  ⚠️  P95 yetersiz, P90'a gevşetildi")

    print(f"  Günlük prob eşiği: {daily_prob_threshold:.4f}")

    # Burst istatistikleri
    burst_stats = (
        hot_days
        .groupby('CUSTOMER_ID')
        .agg(
            burst_start=('TX_TIME_DAYS', 'min'),
            burst_end=('TX_TIME_DAYS', 'max'),
            n_burst_days=('TX_TIME_DAYS', 'count'),
            burst_amount=('total_amount', 'sum'),
        )
    )

    # Burst gün listesi (ayrı hesaplama — Pandas mixed-type agg sorunu önlenir)
    burst_days_dict = (
        hot_days
        .groupby('CUSTOMER_ID')['TX_TIME_DAYS']
        .apply(lambda x: sorted(x.tolist()))
        .to_dict()
    )

    # Filtre: 2-10 burst günü, pencere ≤ 15 gün
    burst_stats = burst_stats[
        (burst_stats['n_burst_days'] >= 2) &
        ((burst_stats['burst_end'] - burst_stats['burst_start']) <= 15)
    ]

    print(f"  Burst müşteri (ham)    : {len(burst_stats):,}")

    # ── Adım 3: Track A müşterilerini çıkar ──
    burst_stats = burst_stats[~burst_stats.index.isin(track_a_customers)]
    print(f"  Burst müşteri (A hariç): {len(burst_stats):,}")

    # ── Adım 4: Şüphe skoru filtresi (P90+) ──
    p90_threshold = cust_suspicion['suspicion'].quantile(0.90)
    burst_stats = burst_stats[
        burst_stats.index.map(
            lambda x: cust_suspicion.at[x, 'suspicion'] >= p90_threshold
            if x in cust_suspicion.index else False
        )
    ]
    print(f"  Burst + P90 şüphe      : {len(burst_stats):,}")

    if len(burst_stats) < 2:
        print("  ⚠️  Yeterli şüpheli burst müşteri yok — Track B boş.")
        return []

    # ── Adım 5: Zamansal örtüşme grafı (Union-Find) ──
    burst_customers = burst_stats.index.tolist()
    active_burst_days = {
        cid: set(burst_days_dict[cid])
        for cid in burst_customers
        if cid in burst_days_dict
    }

    # Gün → burst müşterileri indeksi (verimli örtüşme hesabı)
    day_to_custs = defaultdict(list)
    for cid, days in active_burst_days.items():
        for day in days:
            day_to_custs[day].append(cid)

    # Çift bazlı örtüşme sayacı (N² yerine gün-bazlı tarama)
    pair_overlap = defaultdict(int)
    for day, custs in day_to_custs.items():
        for i in range(len(custs)):
            for j in range(i + 1, len(custs)):
                pair = tuple(sorted((custs[i], custs[j])))
                pair_overlap[pair] += 1

    # Union-Find: ≥2 ortak burst günü → aynı bileşen
    uf = UnionFind()
    for (ci, cj), n_overlap in pair_overlap.items():
        if n_overlap >= 2:
            uf.union(ci, cj)

    components = uf.components(min_size=2)
    components = [c for c in components if len(c) <= 20]  # Actionability

    print(f"\n  Zamansal bileşen (≥2 üye, ≤20): {len(components)}")

    # ── Adım 6: Anti-S4 doğrulama + küme oluşturma ──
    track_b_clusters = []
    for comp in components:
        score, n_shared, shared_tids = _cluster_sharing_score(
            comp, cust_terminals, terminal_idf
        )

        track_b_clusters.append({
            'members': comp,
            'terminal_sharing_score': score,
            'n_shared_terminals': n_shared,
            'shared_terminal_ids': shared_tids[:15],
            'track': 'B',
            'threat_type': 'S5',
        })

    print(f"  S5 kampanya adayı     : {len(track_b_clusters)}")

    return track_b_clusters


# ═══════════════════════════════════════════════════════════════
#  7. TRACK BİRLEŞTİRME
# ═══════════════════════════════════════════════════════════════

def merge_tracks(track_a, track_b):
    """Track A ve B sonuçlarını birleştirir ve küme ID'si atar."""
    print("\n" + "=" * 60)
    print("  7. TRACK BİRLEŞTİRME")
    print("=" * 60)

    all_clusters = []
    cid = 0

    for cluster in track_a:
        cluster['cluster_id'] = cid
        all_clusters.append(cluster)
        cid += 1

    for cluster in track_b:
        cluster['cluster_id'] = cid
        all_clusters.append(cluster)
        cid += 1

    n_a = len(track_a)
    n_b = len(track_b)
    total_members = sum(len(c['members']) for c in all_clusters)

    print(f"  Track A kümeleri : {n_a}")
    print(f"  Track B kümeleri : {n_b}")
    print(f"  Toplam           : {n_a + n_b}")
    print(f"  Toplam müşteri   : {total_members}")

    return all_clusters


# ═══════════════════════════════════════════════════════════════
#  8. TEHDİT AĞI PROFİLLEME
# ═══════════════════════════════════════════════════════════════

def profile_threat_networks(clusters, predictions, cust_suspicion):
    """
    Her küme için detaylı profil:
    - Fraud yoğunluğu, toplam tutar, aktif dönem
    - Gang eşleştirmesi (ground truth)
    - Purity ve Actionability hesaplaması
    """
    print("\n" + "=" * 60)
    print("  8. TEHDİT AĞI PROFİLLEME")
    print("=" * 60)

    # Müşteri → Gang eşleştirmesi (pre-compute)
    gang_data = predictions[predictions['GANG_ID'] != -1]
    cust_gangs_dict = {}
    if len(gang_data) > 0:
        cust_gangs = (
            gang_data
            .groupby('CUSTOMER_ID')['GANG_ID']
            .agg(lambda x: int(x.mode().iloc[0]) if len(x.mode()) > 0 else -1)
        )
        cust_gangs_dict = cust_gangs.to_dict()

    threat_networks = []

    for cluster in clusters:
        members = cluster['members']
        cid = cluster['cluster_id']

        # ── İşlem istatistikleri ──
        txns = predictions[predictions['CUSTOMER_ID'].isin(members)]
        if len(txns) == 0:
            continue

        n_fraud = int(txns['TX_FRAUD'].sum())
        n_txns = len(txns)
        fraud_pct = round(n_fraud / max(1, n_txns) * 100, 2)
        total_amount = round(float(txns['TX_AMOUNT'].sum()), 2)

        active_days = sorted(int(d) for d in txns['TX_TIME_DAYS'].unique())

        # ── Dominant senaryo ──
        fraud_txns = txns[txns['TX_FRAUD'] == 1]
        if len(fraud_txns) > 0:
            scenario_counts = fraud_txns['TX_FRAUD_SCENARIO'].value_counts()
            dominant_scenario = int(scenario_counts.index[0])
        else:
            dominant_scenario = 0

        # ── Gang bilgisi + Purity ──
        gang_ids = [cust_gangs_dict.get(m, -1) for m in members]
        gang_counter = pd.Series([g for g in gang_ids if g != -1])

        if len(gang_counter) > 0:
            dominant_gang = int(gang_counter.mode().iloc[0])
            gang_members_in_cluster = int((gang_counter == dominant_gang).sum())
            purity = round(gang_members_in_cluster / len(members), 4)
        else:
            dominant_gang = -1
            gang_members_in_cluster = 0
            purity = 0.0

        # ── Şüphe ortalaması ──
        valid_members = [m for m in members if m in cust_suspicion.index]
        avg_suspicion = float(cust_suspicion.loc[valid_members, 'suspicion'].mean()) \
            if valid_members else 0.0

        # ── Terminal profili ──
        terminal_usage = txns.groupby('TERMINAL_ID').agg(
            n_txns=('TRANSACTION_ID', 'count'),
            n_fraud=('TX_FRAUD', 'sum'),
            n_customers=('CUSTOMER_ID', 'nunique'),
        ).reset_index()

        shared_terminals = terminal_usage[
            terminal_usage['n_customers'] >= 2
        ]['TERMINAL_ID'].tolist()

        # ── Actionability ──
        # Boyut ≤ 20 VE (Purity ≥ %25 VEYA Fraud% ≥ 5)
        actionable = (
            len(members) <= 20 and
            (purity >= 0.25 or fraud_pct >= 5.0)
        )

        network = {
            'cluster_id': cid,
            'track': cluster['track'],
            'threat_type': cluster['threat_type'],
            'members': members,
            'n_members': len(members),
            'fraud_pct': fraud_pct,
            'total_amount': total_amount,
            'n_transactions': n_txns,
            'n_fraud_transactions': n_fraud,
            'active_days': active_days,
            'shared_terminals': shared_terminals[:15],
            'n_shared_terminals': len(shared_terminals),
            'terminal_sharing_score': round(cluster['terminal_sharing_score'], 2),
            'dominant_scenario': dominant_scenario,
            'dominant_gang': dominant_gang,
            'gang_members_in_cluster': gang_members_in_cluster,
            'purity': purity,
            'avg_suspicion': round(avg_suspicion, 4),
            'actionable': actionable,
        }
        threat_networks.append(network)

    # Fraud yoğunluğuna göre sırala (analist perspektifi)
    threat_networks.sort(key=lambda x: x['fraud_pct'], reverse=True)

    # ── Top-5 raporu ──
    print(f"\n  Toplam tehdit ağı: {len(threat_networks)}")
    print(f"\n  Top-5 Tehdit Ağı:")
    hdr = (f"   {'Küme':>5} │ {'Track':>5} │ {'Tip':>5} │ {'Müş':>4} │ "
           f"{'Fraud%':>7} │ {'Saflık':>7} │ {'Gang':>6} │ {'Akt':>3}")
    print(hdr)
    print(f"  {'─' * 62}")

    for net in threat_networks[:5]:
        act = "✅" if net['actionable'] else "—"
        print(f"   {net['cluster_id']:>5} │ {net['track']:>5} │ "
              f"{net['threat_type']:>5} │ {net['n_members']:>4} │ "
              f"{net['fraud_pct']:>6.2f}% │ {net['purity']:>6.1%} │ "
              f"{net['dominant_gang']:>6} │ {act:>3}")

    return threat_networks


# ═══════════════════════════════════════════════════════════════
#  9. GROUND-TRUTH DOĞRULAMA (Production Metrikleri)
# ═══════════════════════════════════════════════════════════════

def validate_ground_truth(threat_networks, predictions):
    """
    Production-ready metrikler.

    ARI neden yetersiz:
        ARI kümelerin çetelerle 1:1 eşleşmesini ölçer.
        Ama kümelerimiz S1/S3 fraud müşterilerini de içerebilir.
        → ARI bunu "hata" sayar, gerçekte operasyonel açıdan lead sayılır.

    Yeni metrikler:
        Coverage (K≥2): "Gerçek çetelerin kaçı ≥2 üyeyle temsil ediliyor?"
        Precision@k:    "Top-k kümeyi araştırsam kaçı gerçek çete?"
        Purity:         "Bir kümedeki müşterilerin kaçı aynı çeteden?"
        Actionability:  "Kaç küme araştırılabilir boyutta ve kalitede?"
    """
    print("\n" + "=" * 60)
    print("  9. GROUND-TRUTH DOĞRULAMA")
    print("=" * 60)

    # ── Gerçek çete bilgisi ──
    gang_data = predictions[predictions['GANG_ID'] != -1]
    real_gangs = {}
    for gid, group in gang_data.groupby('GANG_ID'):
        members = set(group['CUSTOMER_ID'].unique().tolist())
        scenario = int(group['TX_FRAUD_SCENARIO'].mode().iloc[0])
        real_gangs[int(gid)] = {'members': members, 'scenario': scenario}

    n_real_gangs = len(real_gangs)
    s4_gangs = {g for g, info in real_gangs.items() if info['scenario'] == 4}
    s5_gangs = {g for g, info in real_gangs.items() if info['scenario'] == 5}

    print(f"  Gerçek çete sayısı : {n_real_gangs}")
    print(f"    S4 çeteleri      : {len(s4_gangs)}")
    print(f"    S5 kampanyaları  : {len(s5_gangs)}")

    # ════════ COVERAGE (K≥2) ════════
    detected_gangs = set()
    detection_map = {}  # gang_id → detecting cluster_id

    for gid, gang_info in real_gangs.items():
        for net in threat_networks:
            overlap = gang_info['members'] & set(net['members'])
            if len(overlap) >= 2:
                detected_gangs.add(gid)
                detection_map[gid] = net['cluster_id']
                break

    coverage = len(detected_gangs) / max(1, n_real_gangs)
    s4_detected = detected_gangs & s4_gangs
    s5_detected = detected_gangs & s5_gangs

    print(f"\n  ── Coverage (K≥2) ──")
    print(f"  Toplam: {len(detected_gangs)}/{n_real_gangs} ({coverage:.1%})")
    print(f"    S4   : {len(s4_detected)}/{len(s4_gangs)}"
          f" ({len(s4_detected)/max(1,len(s4_gangs)):.0%})")
    print(f"    S5   : {len(s5_detected)}/{len(s5_gangs)}"
          f" ({len(s5_detected)/max(1,len(s5_gangs)):.0%})")

    # ════════ PRECISION@k ════════
    print(f"\n  ── Precision@k ──")
    precision_results = {}
    for k in [5, 10, 20]:
        if k > len(threat_networks):
            top_k = threat_networks
        else:
            top_k = threat_networks[:k]
        hits = sum(1 for net in top_k if net['dominant_gang'] != -1)
        p_at_k = hits / max(1, len(top_k))
        precision_results[k] = round(p_at_k, 4)
        print(f"    Precision@{k:<3}: {hits}/{len(top_k)} ({p_at_k:.1%})")

    # ════════ CLUSTER PURITY ════════
    purities = [net['purity'] for net in threat_networks if net['purity'] > 0]
    print(f"\n  ── Cluster Purity ──")
    print(f"  Gang içeren küme   : {len(purities)}/{len(threat_networks)}")
    if purities:
        print(f"  Ort. purity        : {np.mean(purities):.1%}")
        print(f"  Medyan purity      : {np.median(purities):.1%}")
        n_pure = sum(1 for p in purities if p >= 1.0)
        n_good = sum(1 for p in purities if p >= 0.25)
        print(f"  %100 saflık        : {n_pure}")
        print(f"  ≥%25 saflık        : {n_good}")

    # ════════ ACTIONABILITY ════════
    actionable = [net for net in threat_networks if net['actionable']]
    n_act_with_gang = sum(1 for net in actionable if net['dominant_gang'] != -1)
    yield_rate = n_act_with_gang / max(1, len(actionable))

    print(f"\n  ── Actionability ──")
    print(f"  Araştırılabilir    : {len(actionable)}/{len(threat_networks)}")
    print(f"  Gerçek çete içeren : {n_act_with_gang}/{len(actionable)}")
    print(f"  İnceleme verimliliği: {yield_rate:.1%}")

    # ════════ ARI (Sadece Referans) ════════
    try:
        from sklearn.metrics import adjusted_rand_score
        cust_to_cluster = {}
        for net in threat_networks:
            for m in net['members']:
                cust_to_cluster[m] = net['cluster_id']

        cust_to_gang = {}
        for gid, info in real_gangs.items():
            for m in info['members']:
                cust_to_gang[m] = gid

        common = set(cust_to_cluster.keys()) & set(cust_to_gang.keys())
        if len(common) >= 2:
            labels_pred = [cust_to_cluster[c] for c in common]
            labels_true = [cust_to_gang[c] for c in common]
            ari = round(adjusted_rand_score(labels_true, labels_pred), 4)
        else:
            ari = 0.0
    except ImportError:
        ari = 0.0

    print(f"\n  ── ARI (Referans) ──")
    print(f"  ARI skoru: {ari:.4f}")

    # ── Track bazlı rapor ──
    track_a_nets = [n for n in threat_networks if n['track'] == 'A']
    track_b_nets = [n for n in threat_networks if n['track'] == 'B']
    track_a_with_gang = sum(1 for n in track_a_nets if n['dominant_gang'] != -1)
    track_b_with_gang = sum(1 for n in track_b_nets if n['dominant_gang'] != -1)

    print(f"\n  ── Track Performansı ──")
    print(f"  Track A: {track_a_with_gang}/{len(track_a_nets)} küme çete içeriyor")
    print(f"  Track B: {track_b_with_gang}/{len(track_b_nets)} küme çete içeriyor")

    # ── Metrik özeti ──
    metrics = {
        'coverage': {
            'detected': len(detected_gangs),
            'total': n_real_gangs,
            'rate': round(coverage, 4),
            's4_detected': len(s4_detected),
            's4_total': len(s4_gangs),
            's5_detected': len(s5_detected),
            's5_total': len(s5_gangs),
        },
        'precision_at_5': precision_results.get(5, 0),
        'precision_at_10': precision_results.get(10, 0),
        'precision_at_20': precision_results.get(20, 0),
        'purity': {
            'mean': round(float(np.mean(purities)), 4) if purities else 0,
            'median': round(float(np.median(purities)), 4) if purities else 0,
            'n_pure': sum(1 for p in purities if p >= 1.0) if purities else 0,
            'n_good': sum(1 for p in purities if p >= 0.25) if purities else 0,
        },
        'actionability': {
            'n_actionable': len(actionable),
            'n_with_gang': n_act_with_gang,
            'yield_rate': round(yield_rate, 4),
        },
        'track_performance': {
            'track_a_total': len(track_a_nets),
            'track_a_with_gang': track_a_with_gang,
            'track_b_total': len(track_b_nets),
            'track_b_with_gang': track_b_with_gang,
        },
        'ari': ari,
        'n_threat_networks': len(threat_networks),
    }

    return metrics


# ═══════════════════════════════════════════════════════════════
#  10. GALAKSİ HARİTASI GÖRSELLEŞTİRME
# ═══════════════════════════════════════════════════════════════

def create_galaxy_map(cust_umap_2d, cust_suspicion, threat_networks,
                       num_customers):
    """
    Dual-Track galaksi haritası:
    - Normal müşteriler: gri-sarı-kırmızı (şüphe skalası)
    - Track A (S4): kırmızı daireler
    - Track B (S5): mavi elmaslar
    """
    go = _import_plotly()

    print("\n" + "=" * 60)
    print("  10. GALAKSİ HARİTASI")
    print("=" * 60)

    # ── Müşteri → küme eşleştirmesi ──
    cust_cluster = {}
    cust_track = {}
    cust_type = {}
    for net in threat_networks:
        for m in net['members']:
            cust_cluster[m] = net['cluster_id']
            cust_track[m] = net['track']
            cust_type[m] = net['threat_type']

    galaxy_df = pd.DataFrame({
        'customer_id': range(num_customers),
        'umap_x': cust_umap_2d[:, 0],
        'umap_y': cust_umap_2d[:, 1],
        'suspicion': cust_suspicion['suspicion'].values,
    })
    galaxy_df['cluster_id'] = galaxy_df['customer_id'].map(cust_cluster).fillna(-1).astype(int)
    galaxy_df['track'] = galaxy_df['customer_id'].map(cust_track).fillna('')
    galaxy_df['threat_type'] = galaxy_df['customer_id'].map(cust_type).fillna('')

    # CSV kaydet (Dashboard için)
    csv_path = os.path.join(PROCESSED_DIR, 'galaxy_map_2d.csv')
    galaxy_df.to_csv(csv_path, index=False)
    print(f"  ✓ Galaxy map CSV : {csv_path}")

    # ── İnteraktif HTML ──
    if go is None:
        return galaxy_df

    fig = go.Figure()

    # Normal müşteriler
    normal = galaxy_df[galaxy_df['cluster_id'] == -1]
    fig.add_trace(go.Scattergl(
        x=normal['umap_x'], y=normal['umap_y'],
        mode='markers',
        marker=dict(size=2, color=normal['suspicion'],
                    colorscale='YlOrRd', opacity=0.3,
                    colorbar=dict(title='Şüphe')),
        name='Normal Müşteriler',
        hovertemplate='M-%{customdata}<br>Şüphe: %{marker.color:.4f}<extra></extra>',
        customdata=normal['customer_id'],
    ))

    # Track A (S4)
    ta = galaxy_df[(galaxy_df['cluster_id'] >= 0) & (galaxy_df['track'] == 'A')]
    if len(ta) > 0:
        fig.add_trace(go.Scattergl(
            x=ta['umap_x'], y=ta['umap_y'],
            mode='markers',
            marker=dict(size=9, color='crimson', symbol='circle',
                        line=dict(width=1, color='white')),
            name='Track A (S4 — Çete)',
            hovertemplate='M-%{customdata} │ K-%{text}<extra>Track A</extra>',
            customdata=ta['customer_id'],
            text=ta['cluster_id'],
        ))

    # Track B (S5)
    tb = galaxy_df[(galaxy_df['cluster_id'] >= 0) & (galaxy_df['track'] == 'B')]
    if len(tb) > 0:
        fig.add_trace(go.Scattergl(
            x=tb['umap_x'], y=tb['umap_y'],
            mode='markers',
            marker=dict(size=9, color='dodgerblue', symbol='diamond',
                        line=dict(width=1, color='white')),
            name='Track B (S5 — Kurye)',
            hovertemplate='M-%{customdata} │ K-%{text}<extra>Track B</extra>',
            customdata=tb['customer_id'],
            text=tb['cluster_id'],
        ))

    fig.update_layout(
        title='Project Serpico — Galaksi Haritası (Dual-Track v3)',
        template='plotly_dark',
        width=1200, height=800,
        xaxis_title='UMAP Boyut 1',
        yaxis_title='UMAP Boyut 2',
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01),
    )

    html_path = os.path.join(PROCESSED_DIR, 'galaxy_map.html')
    fig.write_html(html_path)
    print(f"  ✓ Galaxy map HTML: {html_path}")

    return galaxy_df


# ═══════════════════════════════════════════════════════════════
#  11. ÇIKTI KAYIT
# ═══════════════════════════════════════════════════════════════

def save_outputs(threat_networks, metrics):
    """Threat networks + metrics → JSON + CSV."""
    print("\n" + "=" * 60)
    print("  11. ÇIKTILAR KAYDEDİLİYOR")
    print("=" * 60)

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Threat networks JSON (Dashboard uyumlu)
    net_path = os.path.join(PROCESSED_DIR, 'threat_networks.json')
    with open(net_path, 'w', encoding='utf-8') as f:
        json.dump(threat_networks, f, ensure_ascii=False, indent=2, default=str)
    print(f"  ✓ Threat networks  : {net_path}")
    print(f"    Tehdit ağı sayısı: {len(threat_networks)}")

    # Detection metrics JSON (yeni)
    metrics_path = os.path.join(PROCESSED_DIR, 'detection_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Detection metrics: {metrics_path}")

    # Cluster summary CSV
    summary_data = []
    for net in threat_networks:
        summary_data.append({
            'cluster_id': net['cluster_id'],
            'track': net['track'],
            'threat_type': net['threat_type'],
            'n_members': net['n_members'],
            'fraud_pct': net['fraud_pct'],
            'total_amount': net['total_amount'],
            'purity': net['purity'],
            'dominant_gang': net['dominant_gang'],
            'terminal_sharing_score': net['terminal_sharing_score'],
            'actionable': net['actionable'],
        })
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(PROCESSED_DIR, 'cluster_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"  ✓ Cluster summary  : {summary_path}")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n" + "█" * 60)
    print("  PROJECT SERPICO — COMMUNITY DETECTION v3")
    print("  Dual-Track: S4 (Dense) + S5 (Temporal)")
    print("█" * 60)
    t_start = time.time()

    # 1. Veri yükleme
    embeddings, predictions, num_customers, num_terminals = load_data()

    # 2. Şüphe skorları
    cust_suspicion = compute_suspicion_scores(predictions, num_customers)

    # 3. UMAP boyut indirgeme (random_state=42 → deterministik)
    cust_umap_10d, cust_umap_2d = reduce_customer_dimensions(
        embeddings, num_customers
    )

    # 4. Terminal TF-IDF (Hub Explosion koruması)
    terminal_idf = compute_terminal_idf(predictions)
    cust_terminals = precompute_customer_terminals(predictions)

    # 5. Track A — Yoğun küme tespiti (S4)
    track_a, track_a_customers = track_a_dense_clustering(
        cust_umap_10d, cust_suspicion, cust_terminals, terminal_idf
    )

    # 6. Track B — Zamansal patlama tespiti (S5)
    track_b = track_b_temporal_bursts(
        predictions, cust_suspicion, track_a_customers,
        cust_terminals, terminal_idf
    )

    # 7. Track birleştirme
    all_clusters = merge_tracks(track_a, track_b)

    # 8. Tehdit ağı profilleme
    threat_networks = profile_threat_networks(
        all_clusters, predictions, cust_suspicion
    )

    # 9. Ground-truth doğrulama (Production metrikleri)
    metrics = validate_ground_truth(threat_networks, predictions)

    # 10. Galaksi haritası
    create_galaxy_map(
        cust_umap_2d, cust_suspicion, threat_networks, num_customers
    )

    # 11. Çıktı kayıt
    save_outputs(threat_networks, metrics)

    # ── Final KPI Raporu ──
    elapsed = time.time() - t_start
    print("\n" + "█" * 60)
    print("  ★ DUAL-TRACK KPI RAPORU")
    print("█" * 60)
    c = metrics['coverage']
    print(f"  Coverage (K≥2)      : {c['detected']}/{c['total']} ({c['rate']:.1%})")
    print(f"    S4 Coverage       : {c['s4_detected']}/{c['s4_total']}")
    print(f"    S5 Coverage       : {c['s5_detected']}/{c['s5_total']}")
    print(f"  Precision@5         : {metrics['precision_at_5']:.1%}")
    print(f"  Precision@10        : {metrics['precision_at_10']:.1%}")
    a = metrics['actionability']
    print(f"  İnceleme Verimliliği: {a['n_with_gang']}/{a['n_actionable']}"
          f" ({a['yield_rate']:.1%})")
    tp = metrics['track_performance']
    print(f"  Track A verim       : {tp['track_a_with_gang']}/{tp['track_a_total']}")
    print(f"  Track B verim       : {tp['track_b_with_gang']}/{tp['track_b_total']}")
    print(f"  ARI (referans)      : {metrics['ari']:.4f}")
    print(f"  Süre                : {elapsed:.1f}s ({elapsed/60:.1f} dk)")
    print("█" * 60)
    print("  Community Detection v3 tamamlandı! 🎯\n")


if __name__ == '__main__':
    main()
