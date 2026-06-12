"""
Project Serpico — Sentinel V2: Node Feature Engineering
========================================================
Müşteri ve terminal düğümleri için istatistiksel profil özellikleri.

Kritik Tasarım Kuralı:
    Tüm özellikler SADECE train_mask kapsamındaki işlemlerden hesaplanır.
    Val/test verisi kesinlikle kullanılmaz (data leakage önlemi).
    Train setinde hiç işlemi olmayan düğümler → 0 ile doldurulur.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


# ═══════════════════════════════════════════════════════════════
#  Node Feature Tanımları
# ═══════════════════════════════════════════════════════════════

NODE_FEATURE_COLS = [
    'avg_amount',       # Ortalama işlem tutarı
    'std_amount',       # İşlem tutarı standart sapması
    'tx_count',         # Toplam işlem sayısı
    'unique_partners',  # Kaç farklı karşı tarafla etkileşim
    'is_customer',      # 1.0 = müşteri, 0.0 = terminal (tip ayırıcısı)
]


# ═══════════════════════════════════════════════════════════════
#  Ana Fonksiyon
# ═══════════════════════════════════════════════════════════════

def compute_node_features(
    transactions_df: pd.DataFrame,
    train_mask: np.ndarray,
    num_customers: int,
    num_terminals: int,
) -> torch.Tensor:
    """
    Train verisi üzerinden her düğüm için profil özellikleri hesaplar.

    Düğüm sıralaması:
        [0, num_customers)        → müşteri düğümleri
        [num_customers, num_nodes) → terminal düğümleri

    Parameters
    ----------
    transactions_df : pd.DataFrame
        Feature engineering uygulanmış DataFrame.
        Gerekli sütunlar: CUSTOMER_ID, TERMINAL_ID, TX_AMOUNT, TRANSACTION_ID
    train_mask : np.ndarray (bool)
        Train verisini gösteren boolean maske (transactions_df ile aynı uzunlukta)
    num_customers : int
        Toplam benzersiz müşteri sayısı
    num_terminals : int
        Toplam benzersiz terminal sayısı

    Returns
    -------
    torch.Tensor
        shape: [num_customers + num_terminals, 5]
        Sütun sırası: avg_amount, std_amount, tx_count, unique_partners, is_customer
    """
    print("Node feature hesaplaması başlıyor (sadece train verisi)...")

    # ── Sadece train verisini al ──
    train_df = transactions_df.loc[train_mask].copy()
    print(f"  Train işlem sayısı: {len(train_df):,}")

    # ──────────────────────────────────────────────────────────
    #  1. MÜŞTERİ ÖZELLİKLERİ
    # ──────────────────────────────────────────────────────────
    cust_stats = train_df.groupby('CUSTOMER_ID').agg(
        avg_amount=('TX_AMOUNT', 'mean'),
        std_amount=('TX_AMOUNT', 'std'),
        tx_count=('TRANSACTION_ID', 'count'),
        unique_partners=('TERMINAL_ID', 'nunique'),
    )

    # Tüm müşteri ID'lerini kapsayacak şekilde genişlet
    # Train'de hiç işlemi olmayan müşteriler → 0
    cust_features = cust_stats.reindex(range(num_customers), fill_value=0.0)
    cust_features['is_customer'] = 1.0
    cust_features = cust_features.fillna(0.0)  # std: tek işlem → NaN → 0
    print(f"  ✓ Müşteri özellikleri: {len(cust_features)} düğüm")

    # ──────────────────────────────────────────────────────────
    #  2. TERMİNAL ÖZELLİKLERİ
    # ──────────────────────────────────────────────────────────
    term_stats = train_df.groupby('TERMINAL_ID').agg(
        avg_amount=('TX_AMOUNT', 'mean'),
        std_amount=('TX_AMOUNT', 'std'),
        tx_count=('TRANSACTION_ID', 'count'),
        unique_partners=('CUSTOMER_ID', 'nunique'),
    )

    term_features = term_stats.reindex(range(num_terminals), fill_value=0.0)
    term_features['is_customer'] = 0.0
    term_features = term_features.fillna(0.0)
    print(f"  ✓ Terminal özellikleri: {len(term_features)} düğüm")

    # ──────────────────────────────────────────────────────────
    #  3. BİRLEŞTİR VE NORMALİZE ET
    # ──────────────────────────────────────────────────────────
    # Sıralama: [müşteriler | terminaller] — edge_index ile tutarlı
    all_features = pd.concat([cust_features, term_features], ignore_index=True)

    # Sayısal sütunları ölçekle (is_customer hariç — binary ayırıcı)
    cols_to_scale = ['avg_amount', 'std_amount', 'tx_count', 'unique_partners']
    scaler = StandardScaler()
    all_features[cols_to_scale] = scaler.fit_transform(all_features[cols_to_scale])

    # Tensor'a dönüştür
    node_features = torch.tensor(
        all_features[NODE_FEATURE_COLS].values,
        dtype=torch.float,
    )

    num_nodes = num_customers + num_terminals
    print(f"\nNode features tamamlandı → shape: {list(node_features.shape)}")
    print(f"  {num_nodes} düğüm × {node_features.shape[1]} özellik")

    return node_features
