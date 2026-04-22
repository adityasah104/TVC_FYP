import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


# =========================
# VSM-BIASED GAT LAYER
# =========================
class VSMBiasedGATLayer(nn.Module):
    def __init__(self, in_channels, out_channels, edge_dim=8,
                 heads=4, dropout=0.1):
        super().__init__()

        self.gat = GATConv(
            in_channels=in_channels,
            out_channels=out_channels // heads,
            heads=heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=True,
        )

        self.lambda_vsm = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ELU()

    def forward(self, x, edge_index, edge_attr):
        out = self.gat(x, edge_index, edge_attr=edge_attr)

        # VSM bias
        vsm_log_s = edge_attr[:, 6].unsqueeze(1)

        # Clamp to prevent extreme values
        vsm_log_s = torch.clamp(vsm_log_s, -5.0, 5.0)

        vsm_bias_signal = self.lambda_vsm * vsm_log_s

        vsm_node_agg = torch.zeros(x.size(0), 1, device=x.device)
        vsm_node_agg.scatter_add_(
            0,
            edge_index[1].unsqueeze(1),
            vsm_bias_signal
        )
        vsm_node_agg = vsm_node_agg / (edge_index.size(1) + 1e-6)
        vsm_node_agg = torch.clamp(vsm_node_agg, -10.0, 10.0)
        gate = torch.sigmoid(vsm_node_agg)

        # Prevent complete suppression
        gate = torch.clamp(gate, 0.1, 1.0)

        out = out * gate

        out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)

        return out


# =========================
# ENCODER
# =========================
class VSMGNNEncoder(nn.Module):
    def __init__(self, node_in=10, edge_in=8, hidden_dim=256,
                 n_layers=6, heads=4, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Linear(node_in, hidden_dim)

        self.layers = nn.ModuleList([
            VSMBiasedGATLayer(hidden_dim, hidden_dim,
                              edge_dim=edge_in,
                              heads=heads,
                              dropout=dropout)
            for _ in range(n_layers)
        ])

    def forward(self, data):
        x = self.input_proj(data.x)
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        for layer in self.layers:
            x = x + 0.5 * layer(x, edge_index, edge_attr)

        batch = data.batch if hasattr(data, 'batch') and data.batch is not None \
            else torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)

        h_mean = global_mean_pool(x, batch)
        h_max = global_max_pool(x, batch)
        h_graph = torch.cat([h_mean, h_max], dim=-1)

        return x, h_graph, batch


# =========================
# HEAD A
# =========================
class HeadA_ModeRouter(nn.Module):
    def __init__(self, graph_embed_dim=512, vsm_feat_dim=4, hidden=256):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(graph_embed_dim + vsm_feat_dim, hidden),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, h_graph, vsm_eigvals, vsm_cond):
        # vsm_eigvals: (B, 3), vsm_cond: (B, 1)
        vsm_feats = torch.cat([vsm_eigvals, vsm_cond], dim=-1)  # (B, 4)
        inp = torch.cat([h_graph, vsm_feats], dim=-1)           # (B, 512+4)
        return self.mlp(inp)                                     # (B, 2)


# =========================
# HEAD B
# =========================
class HeadB_WarmStart(nn.Module):
    def __init__(self, node_embed_dim=256, hidden=128):
        super().__init__()

        self.vm_head = nn.Sequential(
            nn.Linear(node_embed_dim + 1, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

        self.va_head = nn.Sequential(
            nn.Linear(node_embed_dim + 1, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, 1),
            nn.Tanh(),
        )

        self.VM_SCALE = 0.12
        self.VM_CENTER = 1.0
        self.VA_SCALE = 0.45

    def forward(self, node_embeddings, leverage_scores):
        lev = leverage_scores.unsqueeze(-1)
        inp = torch.cat([node_embeddings, lev], dim=-1)

        vm_raw = self.vm_head(inp).squeeze(-1)
        va_raw = self.va_head(inp).squeeze(-1)

        vm_pred = self.VM_CENTER + self.VM_SCALE * (2 * vm_raw - 1)
        va_pred = self.VA_SCALE * va_raw

        return vm_pred, va_pred


# =========================
# HEAD C
# =========================
class HeadC_ShuntPolicy(nn.Module):
    def __init__(self, node_embed_dim=256, max_shunt_steps=5, hidden=128):
        super().__init__()

        self.max_steps = max_shunt_steps

        self.policy = nn.Sequential(
            nn.Linear(node_embed_dim + 1, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, max_shunt_steps + 1),
        )

    def forward(self, node_embeddings, leverage_scores, shunt_bus_indices):
        if len(shunt_bus_indices) == 0:
            dummy = torch.zeros(1, self.max_steps + 1,
                                device=node_embeddings.device)
            return dummy, torch.zeros(1, dtype=torch.long,
                                      device=node_embeddings.device), None

        emb = node_embeddings[shunt_bus_indices]
        lev = leverage_scores[shunt_bus_indices].unsqueeze(-1)

        inp = torch.cat([emb, lev], dim=-1)
        logits = self.policy(inp)

        probs = F.softmax(logits, dim=-1)
        steps = torch.arange(self.max_steps + 1,
                             device=logits.device).float()

        hard = logits.argmax(dim=-1)
        soft = (probs * steps.unsqueeze(0)).sum(dim=-1)

        return logits, hard, soft


# =========================
# FULL MODEL
# =========================
class VSMGNNModel(nn.Module):
    def __init__(self, node_in=10, edge_in=8, hidden_dim=256,
                 n_layers=6, heads=4, dropout=0.1, max_shunt_steps=5):
        super().__init__()

        self.encoder = VSMGNNEncoder(
            node_in, edge_in, hidden_dim, n_layers, heads, dropout
        )

        self.head_a = HeadA_ModeRouter(hidden_dim * 2)
        self.head_b = HeadB_WarmStart(hidden_dim)
        self.head_c = HeadC_ShuntPolicy(hidden_dim, max_shunt_steps)

    def forward(self, data):
        node_emb, h_graph, batch = self.encoder(data)

        B = h_graph.shape[0]

        # ------------------------------------------------------------------
        # FIX: PyG batching concatenates per-graph tensors along dim-0.
        #
        # vsm_eigvals is stored as shape (3,) per graph, so after batching
        # it becomes (B*3,) — reshape it back to (B, 3).
        #
        # vsm_cond is stored as shape (1,) per graph, so after batching
        # it becomes (B,) — reshape it to (B, 1).
        # ------------------------------------------------------------------
        vsm_eigvals = data.vsm_eigvals.view(B, 3)   # (B, 3)
        vsm_cond    = data.vsm_cond.view(B, 1)       # (B, 1)

        mode_logits = self.head_a(h_graph, vsm_eigvals, vsm_cond)

        leverage = data.x[:, 9]
        vm_pred, va_pred = self.head_b(node_emb, leverage)
        vm_pred = torch.clamp(vm_pred, 0.9, 1.1)
        va_pred = torch.clamp(va_pred, -3.14, 3.14)

        shunt_mask = data.x[:, 8] > 0.5
        shunt_indices = shunt_mask.nonzero(as_tuple=True)[0]

        shunt_logits, shunt_pred_hard, shunt_pred_soft = self.head_c(
            node_emb, leverage, shunt_indices
        )

        return {
            'mode_logits':      mode_logits,
            'vm_pred':          vm_pred,
            'va_pred':          va_pred,
            'shunt_logits':     shunt_logits,
            'shunt_pred_hard':  shunt_pred_hard,
            'shunt_pred_soft':  shunt_pred_soft,
            'shunt_indices':    shunt_indices,
        }