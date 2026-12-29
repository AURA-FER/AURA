import numpy as np
import torch

from .constants import AUS, CLASSES, COOCCURRING, NEUTRAL, PROTOTYPICAL


def facs_prior(cooccurrence_weight=0.5):
    prior = torch.zeros(len(CLASSES), len(AUS))
    for c, name in enumerate(CLASSES):
        for au in COOCCURRING[name]:
            prior[c, AUS.index(au)] = cooccurrence_weight
        for au in PROTOTYPICAL[name]:
            prior[c, AUS.index(au)] = 1.0
    return prior


def data_prior(au, labels):
    prior = torch.zeros(len(CLASSES), au.shape[1])
    for c in range(len(CLASSES)):
        selected = au[labels == c]
        if c != NEUTRAL and len(selected):
            mean = selected.mean(0)
            prior[c] = mean / mean.max().clamp(min=1e-8)
    return prior


def comembership(prior):
    return torch.minimum(prior[:, :, None], prior[:, None, :]).amax(0)


def cooccurrence(au):
    active = (au > 0.5).float()
    joint = active.T @ active
    conditional = joint / active.sum(0).clamp(min=1.0)
    return (conditional + conditional.T) / 2


def build_prior(cfg, au, labels):
    au = torch.nan_to_num(au, nan=0.0)
    facs = facs_prior(cfg.cooccurrence_weight)
    if cfg.empirical:
        facs = torch.from_numpy(np.load(cfg.empirical)["prior"]).float()
    data = data_prior(au, labels)
    if cfg.shuffle:
        order = torch.randperm(len(AUS))
        facs, data = facs[:, order], data[:, order]
    prior = cfg.rho * facs + (1 - cfg.rho) * data
    adjacency = (comembership(facs) + cooccurrence(au)) / 2
    return prior, adjacency
