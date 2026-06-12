"""
ORION — Project Serpico Fraud İstihbarat Paneli
====================================================
Sentinel GNN modelinin ürettiği tehdit ağlarını
interaktif olarak görselleştirir.

Çalıştırma:
    cd src/orion
    streamlit run orion.py
"""

import os
import sys
import streamlit as st

# ── Modül import yolu ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import (
    load_threat_networks,
    load_galaxy_map,
    load_predictions,
    load_detection_metrics,
)
from utils.formatters import (
    fraud_risk_label,
    threat_type_short,
    format_percentage,
)
from components.kpi_cards import render_kpi_cards
from components.galaxy_map import render_galaxy_map
from components.threat_detail import render_threat_detail
from components.scenario_chart import render_scenario_analysis


# ═══════════════════════════════════════════════════════════════
#  SAYFA AYARLARI
# ═══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="ORION — Fraud İstihbarat Paneli",
    page_icon="🔱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS yükle
css_path = os.path.join(os.path.dirname(__file__), 'assets', 'style.css')
if os.path.exists(css_path):
    with open(css_path, 'r', encoding='utf-8') as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  VERİ YÜKLEME
# ═══════════════════════════════════════════════════════════════

@st.cache_data
def load_all_data():
    """Tüm verileri bir kez yükle."""
    threat_networks = load_threat_networks()
    galaxy_df = load_galaxy_map()
    predictions = load_predictions()
    metrics = load_detection_metrics()
    return threat_networks, galaxy_df, predictions, metrics


threat_networks, galaxy_df, predictions, metrics = load_all_data()


# ═══════════════════════════════════════════════════════════════
#  BAŞLIK
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-title">
    <h1>ORION — Fraud İstihbarat Paneli</h1>
    <p>Project Serpico • SentinelV3 (SAGE + GATv2) • Tehdit Ağı Analizi</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  KPI KARTLARI
# ═══════════════════════════════════════════════════════════════

render_kpi_cards(threat_networks, metrics)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  SIDEBAR — FİLTRELER + TEHDİT LİSTESİ
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔍 Filtreler")

    # Tehdit tipi filtresi
    type_options = ['Tümü', 'S4 Organize Çete', 'S5 Kurye Ağı', 'Bilinmiyor']
    type_filter = st.selectbox("Tehdit Tipi", type_options)

    # Fraud yoğunluğu filtresi
    min_fraud = st.slider("Minimum Fraud Oranı (%)", 0, 50, 0) / 100

    # Üye sayısı filtresi
    min_members = st.slider("Minimum Üye Sayısı", 2, 20, 3)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Filtreleme uygula ──
    filtered_networks = threat_networks.copy()

    if type_filter == 'S4 Organize Çete':
        filtered_networks = [tn for tn in filtered_networks
                             if tn['threat_type'] == 'S4_organized_crime']
    elif type_filter == 'S5 Kurye Ağı':
        filtered_networks = [tn for tn in filtered_networks
                             if tn['threat_type'] == 'S5_courier_network']
    elif type_filter == 'Bilinmiyor':
        filtered_networks = [tn for tn in filtered_networks
                             if tn['threat_type'] == 'unknown']

    filtered_networks = [tn for tn in filtered_networks
                         if tn['fraud_pct'] >= min_fraud]
    filtered_networks = [tn for tn in filtered_networks
                         if tn['n_members'] >= min_members]

    # Fraud yoğunluğuna göre sırala
    filtered_networks.sort(key=lambda x: x['fraud_pct'], reverse=True)

    st.markdown(f"## 📋 Tehdit Ağları ({len(filtered_networks)})")

    # ── Tehdit listesi ──
    if len(filtered_networks) == 0:
        st.info("Filtrelere uygun tehdit ağı bulunamadı.")
        selected_idx = None
    else:
        # Selectbox ile seçim
        options = []
        for tn in filtered_networks:
            risk = fraud_risk_label(tn['fraud_pct'])
            t_short = threat_type_short(tn['threat_type'])
            label = (f"{risk} K{tn['cluster_id']} | {t_short} | "
                     f"{format_percentage(tn['fraud_pct'])} | "
                     f"{tn['n_members']} üye")
            options.append(label)

        selected_label = st.radio(
            "Tehdit ağı seçin:",
            options,
            label_visibility="collapsed",
        )
        selected_idx = options.index(selected_label) if selected_label else 0


# ═══════════════════════════════════════════════════════════════
#  ANA PANEL — SEKMELER
# ═══════════════════════════════════════════════════════════════

# Seçili küme
if selected_idx is not None and selected_idx < len(filtered_networks):
    selected_network = filtered_networks[selected_idx]
    selected_cluster_id = selected_network['cluster_id']
else:
    selected_network = None
    selected_cluster_id = None

tab1, tab2, tab3 = st.tabs([
    "Galaksi Haritası",
    "Tehdit Ağı Detayı",
    "Senaryo Analizi",
])

with tab1:
    render_galaxy_map(galaxy_df, filtered_networks, selected_cluster_id)

with tab2:
    render_threat_detail(selected_network, predictions)

with tab3:
    render_scenario_analysis()


# ═══════════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════════

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.caption(
    "ORION v1.0 • Project Serpico • "
    "Model: SentinelV3 (SAGE + EdgeAware GATv2) • "
    "Pipeline: UMAP(10d) + HDBSCAN + 1-Hop Terminal Analizi"
)
