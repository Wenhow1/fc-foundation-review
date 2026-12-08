"""Opt-in changes to the A2 encoder. Install on the CPU model before making AdamW."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch


class QKNormAttention(nn.MultiheadAttention):
    """GPS self-attention with per-token, per-head RMS-normalized Q and K."""

    @classmethod
    def from_attention(cls, original):
        # Keep the original projections and leave the training RNG untouched.
        with torch.random.fork_rng(devices=[]):
            layer = cls(original.embed_dim, original.num_heads, batch_first=True)
        layer.load_state_dict(original.state_dict())
        return layer

    def forward(
        self, query, key, value, *, key_padding_mask=None, need_weights=True, average_attn_weights=True
    ):
        if key is not query or value is not query:
            raise ValueError("GPS expects self attention")
        batch, nodes, width = query.shape
        heads = self.num_heads
        q, k, v = (
            part.reshape(batch, nodes, heads, self.head_dim).transpose(1, 2)
            for part in F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, -1)
        )
        q, k = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) for x in (q, k))
        valid = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]
        weights = None
        if need_weights:
            logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            if valid is not None:
                logits = logits.masked_fill(~valid, -torch.inf)
            weights = logits.softmax(-1)
            out = weights @ v
            if average_attn_weights:
                weights = weights.mean(1)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid)
        return self.out_proj(out.transpose(1, 2).reshape(batch, nodes, width)), weights


class PreNormGPS(nn.Module):
    """One identity residual around the parallel graph/attention branches, then one around FFN."""

    def __init__(self, block, norm):
        super().__init__()
        self.conv = block.conv
        self.attn = block.attn
        self.mlp = block.mlp
        self.input_norm = norm
        self.ffn_norm = nn.LayerNorm(norm.normalized_shape)

    def forward(self, x, edge_index, batch, *, edge_attr):
        z = self.input_norm(x)
        dense, valid = to_dense_batch(z, batch)
        attention, _ = self.attn(dense, dense, dense, key_padding_mask=~valid, need_weights=False)
        x = x + self.conv(z, edge_index, edge_attr=edge_attr) + attention[valid]
        return x + self.mlp(self.ffn_norm(x))


def configure_encoder(model, *, qk_norm=False, pre_ln=False):
    for i, block in enumerate(model.layers):
        if qk_norm:
            block.attn = QKNormAttention.from_attention(block.attn)
        if pre_ln:
            model.layers[i] = PreNormGPS(block, model.norms[i])
            model.norms[i] = nn.Identity()
    return model
