"""
Orion Dashboard — Senaryo Metrikleri (Canlı Hesaplama)
=========================================================
S1-S5 + Genel Test için XGB/GNN AUPRC/AUROC'u
data/processed/test_predictions_v1_FINAL.csv (donmuş v1 referansı)
üzerinden anlık hesaplar.

_per_scenario_metrics() mantığı sentinel/train_golden_test.py::
per_scenario_metrics ile birebir aynıdır. Doğrudan import edilemiyor:
o modül torch + torch_geometric gerektirir (serpico_main_env), ama
Orion orion_dashboard_env içinde çalışıyor ve bu ağır bağımlılıkları
içermiyor (bkz. docs/Orion_Dashboard_Features.md). Bu yüzden mantık
buraya bire bir taşındı.
"""

import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

# Grafikteki eksen etiketleri (scenario_chart.py'nin önceki hardcoded
# sürümüyle aynı görünüm için).
SCENARIO_LABELS = {
    1: 'S1\nYüksek Tutar',
    2: 'S2\nComp. Terminal',
    3: 'S3\nHesap Çalma',
    4: 'S4\nOrganize Çete',
    5: 'S5\nKurye Ağı',
}


def _per_scenario_metrics(y_true, y_prob, scenarios):
    """sentinel/train_golden_test.py::per_scenario_metrics ile birebir aynı mantık."""
    results = {}
    for sid, sname in SCENARIO_LABELS.items():
        # Normal (TX_FRAUD=0) + Bu senaryonun fraud'ları
        mask = (y_true == 0) | ((scenarios == sid) & (y_true == 1))
        y_sub = y_true[mask]
        p_sub = y_prob[mask]

        n_pos = y_sub.sum()
        if n_pos < 2:
            results[sid] = {'name': sname, 'auprc': None, 'auroc': None, 'n': int(n_pos)}
            continue
        try:
            auprc = average_precision_score(y_sub, p_sub)
            auroc = roc_auc_score(y_sub, p_sub)
        except ValueError:
            auprc, auroc = None, None

        results[sid] = {'name': sname, 'auprc': auprc, 'auroc': auroc, 'n': int(n_pos)}

    return results


def _lift_pct(gnn, xgb):
    """GNN'in XGB'ye göre göreli AUPRC kazancı (%)."""
    if gnn is None or xgb is None or xgb == 0:
        return None
    return (gnn - xgb) / xgb * 100.0


@st.cache_data(ttl=3600)
def compute_scenario_results(predictions):
    """
    S1-S5 + Genel Test için XGB/GNN AUPRC/AUROC'u canlı hesaplar.

    Parameters
    ----------
    predictions : pd.DataFrame — test_predictions_v1_FINAL.csv (donmuş)

    Returns
    -------
    dict — scenario_chart.py'nin render_scenario_analysis() için
    ihtiyaç duyduğu tüm dizi/skaler değerler.
    """
    y_true = predictions['TX_FRAUD'].values
    scenarios = predictions['TX_FRAUD_SCENARIO'].values
    gnn_prob = predictions['fraud_prob_gnn'].values
    xgb_prob = predictions['fraud_prob_xgb'].values

    gnn_per_scenario = _per_scenario_metrics(y_true, gnn_prob, scenarios)
    xgb_per_scenario = _per_scenario_metrics(y_true, xgb_prob, scenarios)

    labels, n_list = [], []
    xgb_auprc, gnn_auprc, xgb_auroc, gnn_auroc = [], [], [], []
    for sid in [1, 2, 3, 4, 5]:
        labels.append(SCENARIO_LABELS[sid])
        n_list.append(xgb_per_scenario[sid]['n'])
        xgb_auprc.append(xgb_per_scenario[sid]['auprc'])
        gnn_auprc.append(gnn_per_scenario[sid]['auprc'])
        xgb_auroc.append(xgb_per_scenario[sid]['auroc'])
        gnn_auroc.append(gnn_per_scenario[sid]['auroc'])

    # Genel Test: senaryo ayrımı yok, tüm test seti birlikte.
    labels.append('Genel\nTest')
    n_list.append(int(y_true.sum()))
    xgb_auprc.append(average_precision_score(y_true, xgb_prob))
    gnn_auprc.append(average_precision_score(y_true, gnn_prob))
    xgb_auroc.append(roc_auc_score(y_true, xgb_prob))
    gnn_auroc.append(roc_auc_score(y_true, gnn_prob))

    auprc_lift = [_lift_pct(g, x) for g, x in zip(gnn_auprc, xgb_auprc)]
    auroc_delta = [g - x for g, x in zip(gnn_auroc, xgb_auroc)]

    return {
        'scenarios': labels,
        'n': n_list,
        'xgb_auprc': xgb_auprc,
        'gnn_auprc': gnn_auprc,
        'xgb_auroc': xgb_auroc,
        'gnn_auroc': gnn_auroc,
        'auprc_lift': auprc_lift,
        'auroc_delta': auroc_delta,
    }
