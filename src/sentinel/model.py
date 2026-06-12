"""
Project Serpico — Sentinel: Model Architecture
===================================================
V2: 3 katmanlı GraphSAGE + BatchNorm + MLP sınıflandırıcı.
V3: Hibrit SAGE + GATv2 (Multi-Head Attention) mimarisi.

Edge-Level Sınıflandırma:
    GNN katmanları düğüm temsillerini öğrenir.
    MLP, kaynak+hedef düğüm temsillerini kenar özellikleriyle
    birleştirip her işlem (kenar) için fraud tahmini yapar.
"""

import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, Dropout
from torch_geometric.nn import SAGEConv, GATv2Conv


class SentinelV2(torch.nn.Module):
    """
    GraphSAGE tabanlı kenar düzeyinde dolandırıcılık tespit modeli.

    Residual connections + 3 katmanlı MLP sınıflandırıcı.
    V3 (SentinelV3) ile değiştirildi — geriye dönük uyumluluk için korunmuştur.

    Parameters
    ----------
    node_feat_dim : int
        Düğüm özellik boyutu (varsayılan: 5)
    hidden_channels : int
        GNN katmanlarının gizli boyutu (varsayılan: 128)
    edge_feat_dim : int
        Kenar özellik boyutu (varsayılan: 14 — V3 feature engineering çıktısı)
    out_channels : int
        Çıkış sınıf sayısı (varsayılan: 2 — normal/fraud)
    dropout_rate : float
        Dropout oranı (varsayılan: 0.4)
    """

    def __init__(
        self,
        node_feat_dim: int = 5,
        hidden_channels: int = 128,
        edge_feat_dim: int = 14,
        out_channels: int = 2,
        dropout_rate: float = 0.4,
    ):
        super().__init__()

        self.dropout_rate = dropout_rate

        # ── Düğüm Özellik Projeksiyonu ──
        self.node_proj = Linear(node_feat_dim, hidden_channels)

        # ── 3 Katmanlı GraphSAGE (Residual Connections ile) ──
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, hidden_channels)

        # ── Batch Normalization ──
        self.bn1 = BatchNorm1d(hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        self.bn3 = BatchNorm1d(hidden_channels)

        # ── 3 Katmanlı MLP Sınıflandırıcı ──
        # Giriş: source_embed ⊕ target_embed ⊕ edge_features
        mlp_input_dim = hidden_channels * 2 + edge_feat_dim

        self.classifier = torch.nn.Sequential(
            Linear(mlp_input_dim, hidden_channels),       # 270 → 128
            torch.nn.ReLU(),
            BatchNorm1d(hidden_channels),
            Dropout(dropout_rate),
            Linear(hidden_channels, 64),                   # 128 → 64
            torch.nn.ReLU(),
            Dropout(dropout_rate),
            Linear(64, out_channels),                      # 64 → 2
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        edge_features: torch.Tensor,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass: düğüm temsillerini öğren → kenar tahminleri üret.

        Parameters
        ----------
        x : Tensor [num_batch_nodes, node_feat_dim]
            Batch'teki düğümlerin özellikleri (batch.x)
        edge_index : Tensor [2, num_mp_edges]
            Mesaj iletimi kenarları (batch.edge_index)
        edge_label_index : Tensor [2, num_pred_edges]
            Sınıflandırılacak kenarlar (batch.edge_label_index)
        edge_features : Tensor [num_pred_edges, edge_feat_dim]
            Sınıflandırılacak kenarların özellikleri
        return_embeddings : bool, optional
            True ise logitlerin yanı sıra 128d düğüm vektörlerini de döndürür.
            İstihbarat katmanı (DBSCAN kümeleme) için kullanılır.
            Varsayılan: False (mevcut eğitim akışı bozulmaz)

        Returns
        -------
        Tensor [num_pred_edges, out_channels]
            Her kenar için sınıf logitleri
        veya (return_embeddings=True ise)
        tuple : (logits, node_embeddings)
            logits: Tensor [num_pred_edges, out_channels]
            node_embeddings: Tensor [num_nodes, hidden_channels]
        """
        # ── 1. Düğüm Özellik Projeksiyonu ──
        x = self.node_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # ── 2. GNN Katmanları + Residual Connections ──
        # Residual: x = x + f(x) — erken katman bilgisi korunur
        h = self.conv1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout_rate, training=self.training)
        x = x + h  # residual

        h = self.conv2(x, edge_index)
        h = self.bn2(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout_rate, training=self.training)
        x = x + h  # residual

        h = self.conv3(x, edge_index)
        h = self.bn3(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout_rate, training=self.training)
        x = x + h  # residual

        # ── 3. Kenar Düzeyinde Tahmin ──
        source_embed = x[edge_label_index[0]]
        target_embed = x[edge_label_index[1]]

        combined = torch.cat([source_embed, target_embed, edge_features], dim=-1)

        out = self.classifier(combined)

        if return_embeddings:
            return out, x  # x = [num_nodes, 128] düğüm temsilleri

        return out

    def __repr__(self):
        n_params = sum(p.numel() for p in self.parameters())
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            f"{self.__class__.__name__}(\n"
            f"  node_proj:  {self.node_proj.in_features}d → {self.node_proj.out_features}d\n"
            f"  GNN:        3 × SAGEConv({self.conv1.in_channels} → {self.conv1.out_channels}) + residual\n"
            f"  classifier: {self.classifier[0].in_features}d → MLP(3-layer) → {self.classifier[-1].out_features}d\n"
            f"  dropout:    {self.dropout_rate}\n"
            f"  params:     {n_params:,} total ({n_trainable:,} trainable)\n"
            f")"
        )


# ═══════════════════════════════════════════════════════════════
#  Sentinel V3: Hibrit SAGE + GATv2 Mimarisi
# ═══════════════════════════════════════════════════════════════

class SentinelV3(torch.nn.Module):
    """
    Hibrit GraphSAGE + GATv2 kenar düzeyinde dolandırıcılık tespit modeli.

    Mimari Felsefesi:
        Katman 1 (SAGEConv): Geniş komşuluk taraması — "genel profil" çıkarır.
            Mean aggregation ile hızlı ve kararlı. Ölçeklenmeye hazır.
        Katman 2 (GATv2Conv): Seçici dikkat — "şüpheli bağlantılara" odaklanır.
            Multi-head attention ile farklı şüphe boyutlarını keşfeder.
        Katman 3 (GATv2Conv): Derin dikkat — "çete ağı yapısını" çözümler.
            3-hop bilgiyle organize suç ağlarını deşifre eder.

    Neden Hibrit?
        - SAGE katmanı ölçekte ucuz (O(n)), büyük graflara geçişi kolaylaştırır
        - SAGE eğitim kararlılığı sağlar — GAT'ın attention çökmesini önler
        - GAT katmanları sadece işlenmiş temsiller üzerinde çalışır (daha etkili)
        - Mini-batch sampling'e geçişte SAGE katmanı doğal uyumlu

    GATv2 vs GAT:
        GATv2, orijinal GAT'ın "statik dikkat" limitasyonunu düzeltir.
        GAT'ta dikkat skoru sadece sorgu düğümüne bağlıdır (anahtar görmezden gelir).
        GATv2'de dikkat, hem sorgu hem anahtarın birlikte işlenmesiyle hesaplanır
        → "dinamik dikkat" — daha güçlü ayrım yeteneği.

    Parameters
    ----------
    node_feat_dim : int
        Düğüm özellik boyutu (varsayılan: 5)
    hidden_channels : int
        GNN katmanlarının gizli boyutu (varsayılan: 128)
    edge_feat_dim : int
        Kenar özellik boyutu (varsayılan: 16 — V4 feature engineering)
    out_channels : int
        Çıkış sınıf sayısı (varsayılan: 2 — normal/fraud)
    dropout_rate : float
        Dropout oranı (varsayılan: 0.15)
    num_heads : int
        GATv2 dikkat kafa sayısı (varsayılan: 4)
    """

    def __init__(
        self,
        node_feat_dim: int = 5,
        hidden_channels: int = 128,
        edge_feat_dim: int = 16,
        out_channels: int = 2,
        dropout_rate: float = 0.15,
        num_heads: int = 4,
    ):
        super().__init__()

        self.dropout_rate = dropout_rate
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads  # 128 / 4 = 32

        # ── Düğüm Özellik Projeksiyonu ──
        self.node_proj = Linear(node_feat_dim, hidden_channels)

        # ── Katman 1: GraphSAGE (Geniş Tarama) ──
        # Mean aggregation: hızlı, kararlı, ölçeklenebilir
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)

        # ── Katman 2: GATv2 (Seçici Dikkat + Edge-Aware) ──
        # 4 kafa × 32d = 128d çıkış (concat mode)
        # edge_dim: kenar özellikleri attention skoruna dahil edilir
        # "Bu komşuya dikkat edeyim ÇÜNKÜ aradaki işlem şüpheli"
        self.conv2 = GATv2Conv(
            hidden_channels, self.head_dim,
            heads=num_heads, concat=True,
            dropout=dropout_rate,
            add_self_loops=True,
            edge_dim=edge_feat_dim,  # ★ Kenar özellikleri attention'a giriyor
        )
        self.bn2 = BatchNorm1d(hidden_channels)  # 4*32 = 128

        # ── Katman 3: GATv2 (Derin Dikkat + Edge-Aware) ──
        # 3-hop: çete ağının tamamını kavrar
        self.conv3 = GATv2Conv(
            hidden_channels, self.head_dim,
            heads=num_heads, concat=True,
            dropout=dropout_rate,
            add_self_loops=True,
            edge_dim=edge_feat_dim,  # ★ Kenar özellikleri attention'a giriyor
        )
        self.bn3 = BatchNorm1d(hidden_channels)  # 4*32 = 128

        # ── 3 Katmanlı MLP Sınıflandırıcı ──
        # Giriş: source_embed(128) ⊕ target_embed(128) ⊕ edge_features
        mlp_input_dim = hidden_channels * 2 + edge_feat_dim

        self.classifier = torch.nn.Sequential(
            Linear(mlp_input_dim, hidden_channels),
            torch.nn.ReLU(),
            BatchNorm1d(hidden_channels),
            Dropout(dropout_rate),
            Linear(hidden_channels, 64),
            torch.nn.ReLU(),
            Dropout(dropout_rate),
            Linear(64, out_channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        edge_features: torch.Tensor,
        edge_attr: torch.Tensor = None,
        mp_edge_index: torch.Tensor = None,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass: SAGE(undirected) → GATv2(directed+edge-aware) → GATv2 → MLP.

        Parameters
        ----------
        x : Tensor [num_nodes, node_feat_dim]
        edge_index : Tensor [2, num_edges] — yönlü kenarlar (GATv2 + tahmin)
        edge_label_index : Tensor [2, num_pred_edges] — sınıflandırılacak kenarlar
        edge_features : Tensor [num_pred_edges, edge_feat_dim] — MLP için
        edge_attr : Tensor [num_edges, edge_feat_dim] — GATv2 attention için
        mp_edge_index : Tensor [2, num_mp_edges] — çift yönlü kenarlar (SAGE için)
        return_embeddings : bool — True ise (logits, node_embeddings) döndürür

        Returns
        -------
        Tensor [num_pred_edges, out_channels] veya tuple
        """
        # SAGE için çift yönlü kenarları kullan (varsa), yoksa yönlü
        sage_edges = mp_edge_index if mp_edge_index is not None else edge_index

        # ── 1. Düğüm Özellik Projeksiyonu ──
        x = self.node_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # ── 2. Katman 1: SAGE (Çift Yönlü Geniş Tarama) + Residual ──
        h = self.conv1(x, sage_edges)
        h = self.bn1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout_rate, training=self.training)
        x = x + h  # residual

        # ── 3. Katman 2: GATv2 (Yönlü Edge-Aware Dikkat) + Residual ──
        h = self.conv2(x, edge_index, edge_attr=edge_attr)
        h = self.bn2(h)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout_rate, training=self.training)
        x = x + h  # residual

        # ── 4. Katman 3: GATv2 (Yönlü Edge-Aware Derin Dikkat) + Residual ──
        h = self.conv3(x, edge_index, edge_attr=edge_attr)
        h = self.bn3(h)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout_rate, training=self.training)
        x = x + h  # residual

        # ── 5. Kenar Düzeyinde Tahmin ──
        source_embed = x[edge_label_index[0]]
        target_embed = x[edge_label_index[1]]

        combined = torch.cat([source_embed, target_embed, edge_features], dim=-1)
        out = self.classifier(combined)

        if return_embeddings:
            return out, x  # x = [num_nodes, 128]

        return out

    def __repr__(self):
        n_params = sum(p.numel() for p in self.parameters())
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        hc = self.conv1.out_channels
        return (
            f"{self.__class__.__name__}(\n"
            f"  node_proj:  {self.node_proj.in_features}d → {self.node_proj.out_features}d\n"
            f"  Layer 1:    SAGEConv({hc} → {hc}) — geniş tarama\n"
            f"  Layer 2:    GATv2Conv({hc} → {self.head_dim}×{self.num_heads}={hc}) — edge-aware dikkat\n"
            f"  Layer 3:    GATv2Conv({hc} → {self.head_dim}×{self.num_heads}={hc}) — edge-aware derin dikkat\n"
            f"  classifier: {self.classifier[0].in_features}d → MLP(3-layer) → {self.classifier[-1].out_features}d\n"
            f"  dropout:    {self.dropout_rate}\n"
            f"  params:     {n_params:,} total ({n_trainable:,} trainable)\n"
            f")"
        )

