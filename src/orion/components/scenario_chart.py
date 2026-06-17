"""
Orion Dashboard — Senaryo Analizi Bileşeni
============================================
GNN vs XGBoost AUPRC/AUROC karşılaştırma grafiklerini render eder.

Sayılar hardcoded DEĞİL: data/processed/test_predictions_v1_FINAL.csv
(donmuş v1 referansı) üzerinden utils/scenario_metrics.py ile anlık
hesaplanır. Mantık sentinel/train_golden_test.py::per_scenario_metrics
ile birebir aynıdır.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.data_loader import load_predictions_v1_final
from utils.scenario_metrics import compute_scenario_results


def render_scenario_analysis():
    """GNN vs XGBoost senaryo bazlı karşılaştırma (canlı hesaplanmış)."""

    st.markdown("#### 📊 GNN (Sentinel) vs XGBoost — Altın Test Sonuçları (canlı hesaplama)")

    predictions = load_predictions_v1_final()
    data = compute_scenario_results(predictions)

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

    # ── S4 vurgu annotasyonu (canlı hesaplanan lift) ──
    s4_idx = data['scenarios'].index('S4\nOrganize Çete')
    s4_lift = data['auprc_lift'][s4_idx]
    s4_delta_auroc = data['auroc_delta'][s4_idx]
    if s4_lift is not None:
        fig.add_annotation(
            x=data['scenarios'][s4_idx], y=data['gnn_auprc'][s4_idx],
            text=f'🏆 {s4_lift:+.0f}%', showarrow=True,
            arrowhead=2, font=dict(color='#fbbf24', size=11),
            row=1, col=1,
        )

    st.plotly_chart(fig, use_container_width=True, key='scenario_chart')

    # ── Açıklama (canlı hesaplanan değerlerle) ──
    s5_idx = data['scenarios'].index('S5\nKurye Ağı')
    s5_delta_auroc = data['auroc_delta'][s5_idx]
    st.caption(
        "💡 GNN (Sentinel), topolojik fraud senaryolarında (S4, S5) "
        "XGBoost'a karşı belirgin üstünlük göstermektedir. "
        f"S4 AUPRC'de {s4_lift:+.0f}% lift, S4 AUROC'ta {s4_delta_auroc:+.2f} puan fark "
        f"(S5 AUROC'ta {s5_delta_auroc:+.2f} puan)."
    )
