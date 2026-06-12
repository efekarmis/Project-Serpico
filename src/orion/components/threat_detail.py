"""
Orion Dashboard — Tehdit Detayı Bileşeni
==========================================
Seçilen kümenin detay panelini render eder:
- Özet kartlar (tip, üye, fraud, tutar)
- NetworkX bipartite ağ grafı
- İşlem tablosu
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import networkx as nx
import streamlit as st

from utils.formatters import (
    format_currency, format_percentage,
    fraud_risk_label, threat_type_label,
)
from utils.data_loader import get_cluster_transactions


def render_threat_detail(threat_network, predictions):
    """
    Seçilen tehdit ağının detay panelini render eder.

    Parameters
    ----------
    threat_network : dict — seçilen tehdit ağı profili
    predictions : pd.DataFrame — test tahminleri (cache'li)
    """
    if threat_network is None:
        st.info("⬅️ Sol panelden bir tehdit ağı seçin.")
        return

    tn = threat_network

    # ── Özet Kartlar ──
    st.markdown("#### 📋 Tehdit Ağı Profili")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="detail-card">
            <div class="label">Tehdit Tipi</div>
            <div class="value">{threat_type_label(tn['threat_type'])}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="label">Ağ Büyüklüğü</div>
            <div class="value">{tn['n_members']} Müşteri</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        color = '#ef4444' if tn['fraud_pct'] >= 0.05 else '#f59e0b'
        st.markdown(f"""
        <div class="stat-card" style="border-top: 3px solid {color};">
            <div class="label">Fraud Yoğunluğu</div>
            <div class="value" style="color: {color};">
                {format_percentage(tn['fraud_pct'])}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="detail-card">
            <div class="label">Risk Tutarı</div>
            <div class="value">{format_currency(tn['total_amount'])}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Ek bilgiler ──
    info_col1, info_col2, info_col3 = st.columns(3)
    with info_col1:
        purity_text = f"%{tn['purity'] * 100:.0f}" if tn['purity'] > 0 else "N/A"
        gang_val = tn.get('dominant_gang', -1)
        gang_text = gang_val if gang_val >= 0 else "—"
        st.markdown(f"**Saflık:** {purity_text} | **Gang ID:** {gang_text}")
    with info_col2:
        st.markdown(f"**Aktif Gün:** {tn.get('active_days', 'N/A')}")
    with info_col3:
        st.markdown(f"**İşlem Sayısı:** {tn.get('n_transactions', 0):,}")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Ağ Grafı ve İşlem Tablosu yan yana ──
    graph_col, table_col = st.columns([1, 1])

    with graph_col:
        st.markdown("#### 🕸️ Müşteri-Terminal Ağ Grafı")
        _render_network_graph(tn, predictions)

    with table_col:
        st.markdown("#### 📄 Son İşlemler")
        _render_transaction_table(tn, predictions)


def _render_network_graph(tn, predictions):
    """Müşteri → Terminal bipartite ağ grafı."""

    customers = tn['members']
    txns = get_cluster_transactions(predictions, customers)

    if len(txns) == 0:
        st.warning("Bu küme için test işlemi bulunamadı.")
        return

    # ── NetworkX grafı oluştur ──
    G = nx.Graph()

    # Müşteri düğümleri
    for cid in customers:
        G.add_node(f"M-{cid}", node_type='customer', label=f"M-{cid}")

    # Terminal düğümleri (en çok kullanılan 15'ini al)
    term_counts = txns.groupby('TERMINAL_ID').agg(
        n_txns=('TRANSACTION_ID', 'count'),
        n_fraud=('TX_FRAUD', 'sum'),
        avg_prob=('fraud_prob_gnn', 'mean'),
    ).reset_index().nlargest(15, 'n_txns')

    for _, row in term_counts.iterrows():
        tid = int(row['TERMINAL_ID'])
        G.add_node(
            f"T-{tid}", node_type='terminal', label=f"T-{tid}",
            fraud_rate=row['n_fraud'] / row['n_txns'] if row['n_txns'] > 0 else 0,
        )

    # Kenarlar (müşteri → terminal)
    edge_data = (
        txns[txns['TERMINAL_ID'].isin(term_counts['TERMINAL_ID'])]
        .groupby(['CUSTOMER_ID', 'TERMINAL_ID'])
        .agg(n=('TRANSACTION_ID', 'count'), avg_prob=('fraud_prob_gnn', 'mean'))
        .reset_index()
    )
    for _, row in edge_data.iterrows():
        G.add_edge(
            f"M-{int(row['CUSTOMER_ID'])}",
            f"T-{int(row['TERMINAL_ID'])}",
            weight=row['n'],
            fraud_prob=row['avg_prob'],
        )

    if len(G.edges) == 0:
        st.info("Ağ bağlantısı bulunamadı.")
        return

    # ── Bipartite layout ──
    customer_nodes = [n for n in G.nodes if G.nodes[n].get('node_type') == 'customer']
    terminal_nodes = [n for n in G.nodes if G.nodes[n].get('node_type') == 'terminal']

    pos = {}
    for i, node in enumerate(customer_nodes):
        pos[node] = (0, -i * 1.2)
    for i, node in enumerate(terminal_nodes):
        pos[node] = (3, -i * 1.2 - 0.3)

    # ── Plotly çizim ──
    fig = go.Figure()

    # Kenarlar
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        prob = data.get('fraud_prob', 0)
        color = f'rgba(239, 68, 68, {min(prob * 3, 0.8)})' if prob > 0.1 else \
                'rgba(107, 114, 128, 0.3)'
        width = max(1, data.get('weight', 1) * 0.5)

        fig.add_trace(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode='lines',
            line=dict(width=width, color=color),
            showlegend=False,
            hoverinfo='skip',
        ))

    # Müşteri düğümleri (mavi daireler)
    cx = [pos[n][0] for n in customer_nodes]
    cy = [pos[n][1] for n in customer_nodes]
    fig.add_trace(go.Scatter(
        x=cx, y=cy,
        mode='markers+text',
        marker=dict(size=20, color='#3b82f6', line=dict(width=2, color='white')),
        text=[n for n in customer_nodes],
        textposition='middle left',
        textfont=dict(size=10, color='#93c5fd'),
        name='Müşteriler',
        hoverinfo='text',
    ))

    # Terminal düğümleri (üçgen)
    tx = [pos[n][0] for n in terminal_nodes]
    ty = [pos[n][1] for n in terminal_nodes]
    t_colors = [
        '#ef4444' if G.nodes[n].get('fraud_rate', 0) > 0.05 else '#10b981'
        for n in terminal_nodes
    ]
    fig.add_trace(go.Scatter(
        x=tx, y=ty,
        mode='markers+text',
        marker=dict(
            size=18, color=t_colors, symbol='triangle-right',
            line=dict(width=2, color='white'),
        ),
        text=[n for n in terminal_nodes],
        textposition='middle right',
        textfont=dict(size=10, color='#a5b4fc'),
        name='Terminaller',
        hoverinfo='text',
    ))

    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=10, b=10),
        height=max(300, len(G.nodes) * 25 + 50),
        showlegend=False,
    )

    st.plotly_chart(fig, use_container_width=True, key='network_graph')


def _render_transaction_table(tn, predictions):
    """Seçilen kümenin test işlemleri tablosu."""

    txns = get_cluster_transactions(predictions, tn['members'])

    if len(txns) == 0:
        st.info("Bu küme için test işlemi bulunamadı.")
        return

    # En şüpheli işlemleri üstte göster
    display = (
        txns
        .sort_values('fraud_prob_gnn', ascending=False)
        .head(50)
        [['TX_TIME_DAYS', 'CUSTOMER_ID', 'TERMINAL_ID',
          'TX_AMOUNT', 'TX_FRAUD', 'fraud_prob_gnn']]
        .rename(columns={
            'TX_TIME_DAYS': 'Gün',
            'CUSTOMER_ID': 'Müşteri',
            'TERMINAL_ID': 'Terminal',
            'TX_AMOUNT': 'Tutar (₺)',
            'TX_FRAUD': 'Fraud',
            'fraud_prob_gnn': 'GNN Prob',
        })
    )

    st.dataframe(
        display,
        use_container_width=True,
        height=350,
        column_config={
            'GNN Prob': st.column_config.ProgressColumn(
                'GNN Prob',
                min_value=0, max_value=1,
                format='%.3f',
            ),
            'Tutar (₺)': st.column_config.NumberColumn(
                'Tutar (₺)', format='₺%.2f',
            ),
            'Fraud': st.column_config.CheckboxColumn('Fraud'),
        },
        hide_index=True,
    )
