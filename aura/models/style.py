import torch
from torch import nn


def sample_partners(domains):
    different = domains[:, None] != domains[None, :]
    if not different.any(1).all():
        return torch.randperm(len(domains), device=domains.device)
    scores = torch.rand(different.shape, device=domains.device)
    return scores.masked_fill(~different, -1.0).argmax(1)


class StylePerturbation(nn.Module):
    def __init__(self, alpha=0.1, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(self, features, domains):
        x = features.float()
        mu = x.mean((2, 3), keepdim=True).detach()
        sigma = (x.var((2, 3), keepdim=True, unbiased=False) + self.eps).sqrt().detach()
        partners = sample_partners(domains)
        concentration = torch.full((len(x), 1, 1, 1), self.alpha, device=x.device)
        mix = torch.distributions.Beta(concentration, concentration).sample()
        noise_mu = torch.randn_like(mu) * mu.std(0, keepdim=True, unbiased=False)
        noise_sigma = torch.randn_like(sigma) * sigma.std(0, keepdim=True, unbiased=False)
        new_mu = mix * mu + (1 - mix) * mu[partners] + noise_mu
        new_sigma = mix * sigma + (1 - mix) * sigma[partners] + noise_sigma
        return (new_sigma * (x - mu) / sigma + new_mu).type_as(features)
