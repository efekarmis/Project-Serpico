"""
Orion Dashboard — Senaryo Analizi Bileşeni
============================================
GNN vs XGBoost AUPRC/AUROC karşılaştırma grafiklerini render eder.
10. Deney (Production) sonuçları.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# 10. Deney (Production Model) sonuçları
SCENARIO_RESULTS = {
    'scenarios': ['S1\nYüksek Tutar', 'S2\nComp. Terminal', 'S3\nHesap Çalma',
                  'S4\nOrganize Çete', 'S5\nKurye Ağı'],
    'xgb_auprc': [0.7636, 0.0050, 0.7508, 0.2052, 0.4078],
    'gnn_auprc': [0.8135, 0.0058, 0.8297, 0.2938, 0.4383],
    'xgb_auroc': [0.9904, 0.4678, 0.9347, 0.7136, 0.8175],
    'gnn_auroc': [0.9990, 0.4817, 0.9622, 0.8257, 0.8754],
}


def render_scenario_analysis():
    """GNN vs XGBoost senaryo bazlı karşılaştırma."""

    st.markdown("#### 📊 GNN (Sentinel) vs XGBoost — 10. Deney Sonuçları")

    data = SCENARIO_RESULTS

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('AUPRC (Hassasiyet-Geri Çağırma)', 'AUROC (Ayırt Etme Gücü)'),
        horizontal_spacing=0.12,
    )

    # ── AUPRC ──
    fig.add_trace(go.Bar(
        x=data['scenarios'], y=data['xgb_auprc'],
        name='XGBoost',
        marker_color='#4b5563',
        text=[f'{v:.3f}' for v in data['xgb_auprc']],
        textposition='outside',
        textfont=dict(size=10),
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=data['scenarios'], y=data['gnn_auprc'],
        name='GNN (Sentinel)',
        marker_color='#3b82f6',
        text=[f'{v:.3f}' for v in data['gnn_auprc']],
        textposition='outside',
        textfont=dict(size=10),
    ), row=1, col=1)

    # ── AUROC ──
    fig.add_trace(go.Bar(
        x=data['scenarios'], y=data['xgb_auroc'],
        name='XGBoost',
        marker_color='#4b5563',
        showlegend=False,
        text=[f'{v:.3f}' for v in data['xgb_auroc']],
        textposition='outside',
        textfont=dict(size=10),
    ), row=1, col=2)

    fig.add_trace(go.Bar(
        x=data['scenarios'], y=data['gnn_auroc'],
        name='GNN (Sentinel)',
        marker_color='#3b82f6',
        showlegend=False,
        text=[f'{v:.3f}' for v in data['gnn_auroc']],
        textposition='outside',
        textfont=dict(size=10),
    ), row=1, col=2)

    fig.update_layout(
        barmode='group',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, sans-serif', color='#9ca3af'),
        legend=dict(
            x=0.5, y=-0.15, xanchor='center',
            orientation='h',
            bgcolor='rgba(0,0,0,0)',
            font=dict(size=12),
        ),
        height=450,
        margin=dict(l=50, r=50, t=60, b=80),
    )

    fig.update_yaxes(range=[0, 1.05], gridcolor='rgba(255,255,255,0.05)')

    # S4/S5 vurgu annotasyonları
    fig.add_annotation(
        x='S4\nOrganize Çete', y=0.2938,
        text='🏆 +43%', showarrow=True,
        arrowhead=2, font=dict(color='#fbbf24', size=11),
        row=1, col=1,
    )

    st.plotly_chart(fig, use_container_width=True, key='scenario_chart')

    # Açıklama
    st.caption(
        "💡 GNN (Sentinel), topolojik fraud senaryolarında (S4, S5) "
        "XGBoost'a karşı belirgin üstünlük göstermektedir. "
        "S4 AUPRC'de +43% lift, S4 AUROC'ta +0.11 puan fark."
    )
