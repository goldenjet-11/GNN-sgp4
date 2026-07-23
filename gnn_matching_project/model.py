"""
GNN matching model for space target identification.
Lightweight edge-scoring architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class TargetMatchingGNN(nn.Module):
    """GNN that scores observation-target edges for matching.

    Only scores edges that exist in the graph (top-K candidates),
    avoiding O(N^2) computation.
    """

    def __init__(self,
                 node_feat_dim=7,
                 edge_feat_dim=3,
                 hidden_dim=128,
                 num_layers=2,
                 dropout=0.2):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Node encoder
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Edge encoder
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # GNN layers (GCN is simpler and faster than GAT)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Edge scorer: scores each (obs, target) edge
        self.edge_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, n_obs):
        """Forward pass.

        Args:
            x: Node features [n_obs + n_targets, feat_dim]
            edge_index: Edge connectivity [2, n_edges]
            edge_attr: Edge features [n_edges, edge_feat_dim]
            n_obs: Number of observation nodes

        Returns:
            edge_scores: [n_edges] score for each edge
        """
        # Encode nodes
        x = self.node_encoder(x)

        # Encode edges
        edge_feat = self.edge_encoder(edge_attr)

        # GNN message passing
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)

        # Score each edge
        src, dst = edge_index[0], edge_index[1]
        edge_embeds = torch.cat([x[src], x[dst]], dim=-1)
        edge_scores = self.edge_scorer(edge_embeds).squeeze(-1)

        return edge_scores, x


def compute_matching_loss_and_pred(edge_scores, edge_index, y_true, n_obs,
                                    n_targets):
    """Compute loss and predictions from edge scores.

    For each observation, softmax over its candidate edges to get
    matching probabilities. Loss is cross-entropy.

    Args:
        edge_scores: [n_edges] scores
        edge_index: [2, n_edges]
        y_true: [n_obs] true target indices (global)
        n_obs, n_targets: sizes

    Returns:
        loss, pred_indices [n_obs]
    """
    device = edge_scores.device

    # Only use observation->target direction edges
    obs_mask = edge_index[0] < n_obs
    obs_idx = edge_index[0][obs_mask]
    tgt_idx = edge_index[1][obs_mask] - n_obs  # Remap to [0, n_targets)
    valid_scores = edge_scores[obs_mask]

    # Build sparse score matrix: default to -inf
    scores_matrix = torch.full((n_obs, n_targets), -1e9, device=device)
    scores_matrix[obs_idx, tgt_idx] = valid_scores

    # Softmax over candidates for each observation
    # Use log_softmax for numerical stability
    log_probs = F.log_softmax(scores_matrix, dim=1)

    loss = F.nll_loss(log_probs, y_true)

    pred = scores_matrix.argmax(dim=1)

    return loss, pred
