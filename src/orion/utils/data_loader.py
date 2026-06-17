"""
Orion Dashboard — Veri Yükleme Modülü
======================================
Tüm veri dosyalarını @st.cache_data ile yükler.
15 MB test_predictions bir kez belleğe alınır.
"""

import os
import json
import streamlit as st
import pandas as pd

# ── Path ayarları ──
_SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, '..', '..', '..'))
PROCESSED_DIR = os.path.join(_PROJECT_ROOT, 'data', 'processed')


@st.cache_data(ttl=3600)
def load_threat_networks():
    """Tehdit ağı profillerini yükler (74 KB)."""
    path = os.path.join(PROCESSED_DIR, 'threat_networks.json')
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for tn in data:
        if 'fraud_pct' in tn:
            tn['fraud_pct'] = tn['fraud_pct'] / 100.0
            
        tt = tn.get('threat_type')
        if tt == 'S4':
            tn['threat_type'] = 'S4_organized_crime'
        elif tt == 'S5':
            tn['threat_type'] = 'S5_courier_network'
        elif tt == 'Bilinmiyor':
            tn['threat_type'] = 'unknown'
            
    return data


@st.cache_data(ttl=3600)
def load_detection_metrics():
    """Modellerin tespit metriklerini yükler."""
    path = os.path.join(PROCESSED_DIR, 'detection_metrics.json')
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=3600)
def load_galaxy_map():
    """UMAP 2D koordinatlarını yükler (349 KB)."""
    path = os.path.join(PROCESSED_DIR, 'galaxy_map_2d.csv')
    return pd.read_csv(path)


@st.cache_data(ttl=3600)
def load_cluster_summary():
    """Küme özet tablosunu yükler (4 KB)."""
    path = os.path.join(PROCESSED_DIR, 'cluster_summary.csv')
    return pd.read_csv(path)


@st.cache_data(ttl=3600)
def load_predictions():
    """
    Test tahminlerini yükler (15 MB).
    @st.cache_data sayesinde bir kez yüklenir, bellekte kalır.
    Istemciye tamamı gönderilmez — filtrelenerek kullanılır.
    """
    path = os.path.join(PROCESSED_DIR, 'test_predictions.csv')
    return pd.read_csv(path)


@st.cache_data(ttl=3600)
def load_predictions_v1_final():
    """
    Donmuş v1 referans tahminlerini yükler (test_predictions_v1_FINAL.csv).
    Bu dosya salt-okunur ve bir daha asla otomatik üretilip üzerine
    yazılmaz — sadece Senaryo Analizi'nin canlı metrik hesaplaması
    bu dosyayı okur (mutable test_predictions.csv'yi DEĞİL).
    """
    path = os.path.join(PROCESSED_DIR, 'test_predictions_v1_FINAL.csv')
    return pd.read_csv(path)


def get_cluster_transactions(predictions, customer_ids):
    """
    Seçilen kümenin müşterilerine ait test işlemlerini filtreler.
    15 MB'ın tamamı yerine sadece ilgili dilimi döndürür.

    Parameters
    ----------
    predictions : pd.DataFrame — tam test seti (bellekte cache'li)
    customer_ids : list[int] — seçilen kümedeki müşteri ID'leri

    Returns
    -------
    pd.DataFrame — filtrelenmiş işlemler
    """
    return predictions[predictions['CUSTOMER_ID'].isin(customer_ids)].copy()
