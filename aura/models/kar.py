import torch
from torch import nn
from torch.nn import functional as F


def normalize_adjacency(adjacency):
    matrix = adjacency + torch.eye(len(adjacency), device=adjacency.device, dtype=adjacency.dtype)
    degree = matrix.sum(1).clamp(min=1e-8).rsqrt()
    return degree[:, None] * matrix * degree[None, :]


class AURelationGraph(nn.Module):
    def __init__(self, adjacency, dim, num_layers=2, learned=False):
        super().__init__()
        self.learned = learned
        if learned:
            self.edge_logits = nn.Parameter(torch.zeros_like(adjacency))
        else:
            self.register_buffer("adjacency", normalize_adjacency(adjacency))
        self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_layers)])

    def forward(self, tokens):
        if self.learned:
            edges = self.edge_logits.sigmoid()
            adjacency = normalize_adjacency((edges + edges.T) / 2)
        else:
            adjacency = self.adjacency
        for layer in self.layers:
            tokens = tokens + F.gelu(adjacency @ layer(tokens))
        return tokens


def evidence_scores(au, prior, beta):
    support = au @ prior.T / prior.sum(1).clamp(min=1e-8)
    contradiction = au @ (1 - prior).T / (1 - prior).sum(1).clamp(min=1e-8)
    return support - beta * contradiction
