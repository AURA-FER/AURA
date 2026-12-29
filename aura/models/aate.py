import math

import torch
from torch import nn


class CrossAttention(nn.Module):
    def __init__(self, dim, token_dim):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(token_dim, dim, bias=False)
        self.value = nn.Linear(token_dim, dim, bias=False)
        self.scale = math.sqrt(dim)

    def forward(self, queries, features):
        scores = self.query(queries) @ self.key(features).transpose(1, 2) / self.scale
        attention = scores.softmax(-1)
        return attention @ self.value(features), attention, scores


class DecoderLayer(nn.Module):
    def __init__(self, dim, token_dim):
        super().__init__()
        self.norm_query = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, token_dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, queries, features):
        update, attention, scores = self.cross_attn(self.norm_query(queries), features)
        hidden = queries + update
        return hidden + self.ffn(self.norm_ffn(hidden)), attention, scores


class AUTokenEncoder(nn.Module):
    def __init__(self, num_aus, dim, token_dim, num_layers=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_aus, dim) * 0.02)
        self.layers = nn.ModuleList([DecoderLayer(dim, token_dim) for _ in range(num_layers)])
        self.au_weight = nn.Parameter(torch.randn(num_aus, dim) * 0.02)
        self.au_bias = nn.Parameter(torch.zeros(num_aus))

    def forward(self, dense):
        features = dense.flatten(2).transpose(1, 2)
        tokens = self.queries.expand(len(features), -1, -1)
        for layer in self.layers:
            tokens, attention, scores = layer(tokens, features)
        au_logits = (tokens * self.au_weight).sum(-1) + self.au_bias
        return tokens, au_logits, attention, scores
