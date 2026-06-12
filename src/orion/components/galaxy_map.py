"""
Orion Dashboard — Galaksi Haritası Bileşeni
=============================================
Plotly scatter plot ile 5.000 müşteriyi UMAP 2D uzayında gösterir.
Seçilen küme vurgulanır.
"""

import plotly.graph_objects as go
import streamlit as st


def render_galaxy_map(galaxy_df, threat_networks, selected_cluster_id=None):
    """
    UMAP 2D galaksi haritasını render eder.

    Parameters
    ----------
    galaxy_df : pd.DataFrame — galaxy_map_2d.csv
    threat_networks : list[dict] — tehdit ağı listesi
    selected_cluster_id : int or None — seçili küme
    """
    fig = go.Figure()

    # ── 1. Normal müşteriler (gri arka plan) ──
    normal = galaxy_df[galaxy_df['cluster_id'] < 0]
    fig.add_trace(go.Scattergl(
        x=normal['umap_x'],
        y=normal['umap_y'],
        mode='markers',
        marker=dict(
            size=3,
            color=normal['suspicion'],
            colorscale=[
                [0.0, 'rgba(30, 41, 59, 0.4)'],
                [0.3, 'rgba(250, 204, 21, 0.5)'],
                [0.6, 'rgba(249, 115, 22, 0.7)'],
                [1.0, 'rgba(239, 68, 68, 0.9)'],
            ],
            colorbar=dict(
                title=dict(text='Şüphe Skoru', font=dict(size=11)),
                thickness=12,
                len=0.5,
                y=0.75,
            ),
            opacity=0.4,
        ),
        name='Normal Müşteriler',
        hovertemplate=(
            'Müşteri: %{customdata[0]}<br>'
            'Şüphe: %{customdata[1]:.4f}<br>'
            '<extra></extra>'
        ),
        customdata=normal[['customer_id', 'suspicion']].values,
    ))

    # ── 2. Kümelenmiş müşteriler (renkli) ──
    clustered = galaxy_df[galaxy_df['cluster_id'] >= 0]
    if len(clustered) > 0:
        # Seçili küme hariç diğer kümeler
        if selected_cluster_id is not None:
            others = clustered[clustered['cluster_id'] != selected_cluster_id]
        else:
            others = clustered

        if len(others) > 0:
            fig.add_trace(go.Scattergl(
                x=others['umap_x'],
                y=others['umap_y'],
                mode='markers',
                marker=dict(
                    size=6,
                    color=others['cluster_id'],
                    colorscale='Rainbow',
                    showscale=False,
                    opacity=0.6,
                    line=dict(width=0.5, color='rgba(255,255,255,0.3)'),
                ),
                name='Diğer Tehdit Ağları',
                hovertemplate=(
                    'Müşteri: %{customdata[0]}<br>'
                    'Küme: %{customdata[1]}<br>'
                    'Şüphe: %{customdata[2]:.4f}<br>'
                    '<extra></extra>'
                ),
                customdata=others[['customer_id', 'cluster_id', 'suspicion']].values,
            ))

    # ── 3. Seçili küme (büyük, parlak) ──
    if selected_cluster_id is not None:
        selected = galaxy_df[galaxy_df['cluster_id'] == selected_cluster_id]
        if len(selected) > 0:
            fig.add_trace(go.Scatter(
                x=selected['umap_x'],
                y=selected['umap_y'],
                mode='markers+text',
                marker=dict(
                    size=14,
                    color='#ef4444',
                    symbol='circle',
                    line=dict(width=2, color='white'),
                    opacity=1.0,
                ),
                text=[f"M-{cid}" for cid in selected['customer_id']],
                textposition='top center',
                textfont=dict(size=9, color='#fbbf24'),
                name=f'🎯 Küme {selected_cluster_id}',
                hovertemplate=(
                    'Müşteri: %{customdata[0]}<br>'
                    'Şüphe: %{customdata[1]:.4f}<br>'
                    '<extra>Seçili Küme</extra>'
                ),
                customdata=selected[['customer_id', 'suspicion']].values,
            ))

    # ── Layout ──
    fig.update_layout(
        title=None,
        xaxis=dict(
            title='UMAP Boyut 1', showgrid=True,
            gridcolor='rgba(255,255,255,0.03)',
            zeroline=False,
        ),
        yaxis=dict(
            title='UMAP Boyut 2', showgrid=True,
            gridcolor='rgba(255,255,255,0.03)',
            zeroline=False,
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, sans-serif', color='#9ca3af'),
        legend=dict(
            x=0.01, y=0.99,
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='rgba(255,255,255,0.1)',
            font=dict(size=11),
        ),
        margin=dict(l=40, r=40, t=20, b=40),
        height=550,
    )

    st.plotly_chart(fig, use_container_width=True, key='galaxy_map')
