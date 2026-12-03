"""Set-based alternatives to the transformer blocks of ppo_atari_orbit.PPOAgent: a message-passing GNN and Deep Sets.

The layers are the ones used for the Atari runs of the rebuttal (oc_cleanrl/cleanrl/architectures/gnn.py and
deepsets.py, without the GNN's edge features). Both stacks keep the transformer's interface, so PPOAgent only swaps
``agent.transformer``; Deep Sets additionally applies the post layers after the pooling (rho), see PPOAgent.
"""
import torch
from torch import nn


# ---------------------------------------------------------------------------------------------------------------- GNN
def make_mlp(in_dim, out_dim, num_layers, device):
    assert num_layers >= 1
    layers = []
    for i in range(num_layers):
        layers.append(nn.Linear(in_dim if i == 0 else out_dim, out_dim, device=device))
        if i < num_layers - 1:           # no activation after the last layer
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class GNNLayer(nn.Module):
    """Message passing over the complete graph: message m_ij = MLP_e([h_i, h_j]) (incl. self-messages), aggregated
    over the real senders j, then h_i' = MLP_n([h_i, agg_i])."""

    def __init__(self, emb_dim, num_edge_layers, num_node_layers, pooling, device):
        super().__init__()
        d = emb_dim
        # first edge layer split into receiver / sender halves (same function as Linear(2d, d))
        self.edge_in_i = nn.Linear(d, d, device=device)
        self.edge_in_j = nn.Linear(d, d, bias=False, device=device)
        rest = []
        for _ in range(num_edge_layers - 1):
            rest += [nn.ReLU(), nn.Linear(d, d, device=device)]
        self.edge_rest = nn.Sequential(*rest)   # empty Sequential = identity
        self.node_mlp = make_mlp(2 * d, d, num_node_layers, device)
        if pooling not in ('max', 'mean', 'sum'):
            raise NotImplementedError(pooling)
        self.pooling = pooling

    def _pool(self, msg, valid):
        # msg: [B, N, N, D], valid: broadcastable to [B, N, N, 1], True = use this sender
        fill = float('-inf') if self.pooling == 'max' else 0.0
        msg = msg.masked_fill(~valid, fill)
        if self.pooling == 'max':
            return torch.nan_to_num(msg.max(dim=2).values, neginf=0.0)
        if self.pooling == 'sum':
            return msg.sum(dim=2)
        return msg.sum(dim=2) / valid.sum(dim=2).clamp(min=1)

    def forward(self, x, src_key_padding_mask=None):
        # x: [B, N, D]; src_key_padding_mask: [B, N], True = padding
        B, N, D = x.shape
        msg = self.edge_rest(self.edge_in_i(x).unsqueeze(2) + self.edge_in_j(x).unsqueeze(1))  # [B, N, N, D]
        valid = torch.ones(N, N, dtype=torch.bool, device=x.device)                            # self-messages too
        if src_key_padding_mask is not None:
            valid = valid & ~src_key_padding_mask.unsqueeze(1)                                  # no padded senders
        out = self.node_mlp(torch.cat([x, self._pool(msg, valid.unsqueeze(-1))], dim=-1))
        if src_key_padding_mask is not None:
            out = out.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
        return out


class GNNResidual(nn.Module):
    # post-norm, like nn.TransformerEncoderLayer's default
    def __init__(self, layer, emb_dim, device):
        super().__init__()
        self.layer = layer
        self.norm = nn.LayerNorm(emb_dim, device=device)

    def forward(self, x, src_key_padding_mask=None):
        out = self.norm(x + self.layer(x, src_key_padding_mask=src_key_padding_mask))
        if src_key_padding_mask is not None:
            out = out.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
        return out


class GNNStack(nn.Module):
    """Drop-in replacement for the TransformerEncoder: forward(x, src_key_padding_mask)."""

    def __init__(self, emb_dim, num_blocks, num_edge_layers, num_node_layers, pooling, device):
        super().__init__()
        self.blocks = nn.ModuleList(
            [GNNResidual(GNNLayer(emb_dim, num_edge_layers, num_node_layers, pooling, device), emb_dim, device)
             for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(emb_dim, device=device)

    def forward(self, x, src_key_padding_mask=None):
        for block in self.blocks:
            x = block(x, src_key_padding_mask=src_key_padding_mask)
        x = self.final_norm(x)
        if src_key_padding_mask is not None:
            x = x.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
        return x


# ------------------------------------------------------------------------------------------------------- Deep Sets
def masked_pool(x, keep, kind, keepdim=False):
    # x: [B, N, D]; keep: [B, N, 1], True = real object
    if kind == 'max':
        out = x.masked_fill(~keep, float('-inf')).max(dim=1, keepdim=keepdim).values
        return torch.nan_to_num(out, neginf=0.0)
    if kind == 'sum':
        return (x * keep).sum(dim=1, keepdim=keepdim)
    if kind == 'mean':
        return (x * keep).sum(dim=1, keepdim=keepdim) / keep.sum(dim=1, keepdim=keepdim).clamp(min=1)
    raise NotImplementedError(kind)


class DeepSetsLayer(nn.Module):
    """Permutation-equivariant layer (Zaheer et al., 2017): relu(x Λ + pool(x) Γ)."""

    def __init__(self, emb_dim, pooling, device):
        super().__init__()
        self.lamb = nn.Linear(emb_dim, emb_dim, device=device)
        self.gamma = nn.Linear(emb_dim, emb_dim, bias=False, device=device)
        self.activation = nn.ReLU()
        self.pooling = pooling
        masked_pool(torch.zeros(1, 1, 1), torch.ones(1, 1, 1, dtype=torch.bool), pooling)  # validate

    def forward(self, x, keep):
        return self.activation(self.lamb(x) + self.gamma(masked_pool(x, keep, self.pooling, keepdim=True)))


class DeepSetsResidual(nn.Module):
    # post-norm, like nn.TransformerEncoderLayer and the GNN blocks
    def __init__(self, layer, emb_dim, device):
        super().__init__()
        self.layer = layer
        self.norm = nn.LayerNorm(emb_dim, device=device)

    def forward(self, x, keep):
        return self.norm(x + self.layer(x, keep)) * keep


class DeepSetsStack(nn.Module):
    """num_blocks equivariant blocks followed by a LayerNorm. With num_blocks = 0 this is just a per-object LayerNorm,
    i.e. the plain Deep Sets phi (encoder) -> pool -> rho (post layers)."""

    def __init__(self, emb_dim, num_blocks, pooling, device):
        super().__init__()
        self.blocks = nn.ModuleList(
            [DeepSetsResidual(DeepSetsLayer(emb_dim, pooling, device), emb_dim, device) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(emb_dim, device=device)

    def forward(self, x, keep):
        for block in self.blocks:
            x = block(x, keep)
        return self.final_norm(x) * keep
