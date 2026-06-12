"""
Orion Dashboard — KPI Kartları Bileşeni
========================================
Üst bardaki 4 metrik kartı render eder.
"""

import streamlit as st
from utils.formatters import format_currency


def render_kpi_cards(networks, metrics):
    """
    Üst bardaki KPI kartlarını render eder.

    Parameters
    ----------
    networks : list — threat_networks.json içeriği
    metrics : dict - detection_metrics.json içeriği
    """
    # Hesaplamalar
    n_threats = len(networks)
    
    coverage_dict = metrics.get('coverage', {})
    coverage_rate = coverage_dict.get('rate', 0.0)
    n_detected = coverage_dict.get('detected', 0)
    n_real = coverage_dict.get('total', 0)
    
    total_risk = sum(tn.get('total_amount', 0) for tn in networks)

    # Yüksek riskli ağ sayısı (fraud > %5)
    high_risk = sum(1 for tn in networks if tn.get('fraud_pct', 0) >= 0.05)

    # KPI kartları
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🚨 Tehdit Ağı",
            value=n_threats,
            delta=f"{high_risk} yüksek risk",
        )

    with col2:
        st.metric(
            label="🎯 Kapsama Oranı",
            value=f"%{coverage_rate * 100:.0f}",
            delta=f"{n_detected} / {n_real} çete",
        )

    with col3:
        st.metric(
            label="💰 Risk Tutarı",
            value=format_currency(total_risk),
            delta="toplam şüpheli tutar",
            delta_color="off",
        )

    with col4:
        ari = metrics.get('ari', 0)
        st.metric(
            label="📊 Kümeleme Kalitesi (ARI)",
            value=f"{ari:.3f}" if ari else "N/A",
            delta=f"{n_detected} çete tespit edildi",
        )
