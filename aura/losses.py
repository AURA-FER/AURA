import torch
from torch import nn
from torch.nn import functional as F

from .anchors import anchor_maps
from .models.kar import evidence_scores


def confidence(au):
    return (2 * au - 1).abs()


def au_loss(logits, target, mask):
    loss = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    return ((confidence(target) * loss * mask).sum(1) / mask.sum(1).clamp(min=1.0)).mean()


def anchor_loss(scores, anchors):
    log_attention = scores.float().log_softmax(-1)
    return F.kl_div(log_attention, anchors, reduction="none").sum(-1).mean()


def knowledge_consistency_loss(logits, au_logits, prior, beta, tau, uniform=False):
    log_p = logits.float().log_softmax(-1)
    if uniform:
        log_q = torch.full_like(log_p, 1.0 / log_p.shape[1]).log()
    else:
        log_q = (evidence_scores(au_logits.float().sigmoid(), prior, beta) / tau).log_softmax(-1)
    forward = F.kl_div(log_p, log_q.detach(), reduction="batchmean", log_target=True)
    backward = F.kl_div(log_q, log_p.detach(), reduction="batchmean", log_target=True)
    return (forward + backward) / 2


class PrototypeAlignment(nn.Module):
    def __init__(self, num_domains, num_cells, dim, momentum=0.9):
        super().__init__()
        self.num_domains = num_domains
        self.momentum = momentum
        self.register_buffer("memory", torch.zeros(num_domains, num_cells, dim))
        self.register_buffer("filled", torch.zeros(num_domains, num_cells, dtype=torch.bool))

    def forward(self, features, weights, domains, normalizer):
        membership = F.one_hot(domains, self.num_domains).float()
        count = torch.einsum("ne,ng->eg", membership, weights)
        batch = torch.einsum("ne,ng,ngd->egd", membership, weights, features) / count.clamp(min=1.0)[..., None]
        present = count > 0
        with torch.no_grad():
            averaged = self.momentum * self.memory + (1 - self.momentum) * batch
            updated = torch.where(self.filled[..., None], averaged, batch)
            self.memory.copy_(torch.where(present[..., None], updated, self.memory))
            self.filled.logical_or_(present)
            filled = self.filled.float()[..., None]
            target = (self.memory * filled).sum(0) / filled.sum(0).clamp(min=1.0)
        distance = (batch - target).square().sum(-1) * present
        return (distance.sum(0) / present.sum(0).clamp(min=1)).sum() / normalizer


def gaussian_mmd(x, y):
    joined = torch.cat([x, y])
    distance = torch.cdist(joined, joined).square()
    off_diagonal = ~torch.eye(len(joined), dtype=torch.bool, device=joined.device)
    bandwidth = distance.detach()[off_diagonal].median().clamp(min=1e-8)
    kernel = (-distance / bandwidth).exp()
    n = len(x)
    return kernel[:n, :n].mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean()


class Objective(nn.Module):
    def __init__(self, cfg, num_sources, num_classes, num_aus, feature_dim):
        super().__init__()
        self.cfg = cfg
        self.num_sources = num_sources
        self.num_classes = num_classes
        form = cfg.invariance.form
        if cfg.loss.inv > 0 and form == "au":
            self.prototypes = PrototypeAlignment(num_sources + 1, 2 * num_aus, cfg.model.dim, cfg.invariance.momentum)
        elif cfg.loss.inv > 0 and form == "class":
            self.prototypes = PrototypeAlignment(num_sources + 1, num_classes, feature_dim, cfg.invariance.momentum)

    def alignment(self, clean, perturbed, batch):
        domains = torch.cat([batch["domain"], torch.full_like(batch["domain"], self.num_sources)])
        form = self.cfg.invariance.form
        if form == "au":
            tokens = F.normalize(torch.cat([clean["tokens"], perturbed["tokens"]]).float(), dim=-1)
            confident = (confidence(batch["au"]) >= self.cfg.invariance.delta) * batch["au_mask"]
            active = (batch["au"] > 0.5).float()
            weights = torch.cat([(1 - active) * confident, active * confident], dim=1).repeat(2, 1)
            covered = batch["au_mask"].any(0).sum().clamp(min=1)
            return self.prototypes(tokens.repeat(1, 2, 1), weights, domains, 2 * covered)
        features = F.normalize(torch.cat([clean["feature"], perturbed["feature"]]).float(), dim=-1)
        if form == "class":
            weights = F.one_hot(batch["label"], self.num_classes).float().repeat(2, 1)
            cells = features[:, None].expand(-1, self.num_classes, -1)
            return self.prototypes(cells, weights, domains, self.num_classes)
        groups = [features[domains == e] for e in range(self.num_sources + 1)]
        pairs = [gaussian_mmd(a, b) for i, a in enumerate(groups) for b in groups[i + 1:]]
        return torch.stack(pairs).mean()

    def forward(self, clean, perturbed, batch, prior):
        cfg = self.cfg
        views = [clean] if perturbed is None else [clean, perturbed]
        terms = {"ce": sum(F.cross_entropy(v["logits"].float(), batch["label"]) for v in views)}
        if cfg.loss.au > 0:
            terms["au"] = sum(au_loss(v["au_logits"], batch["au"], batch["au_mask"]) for v in views) / len(views)
        if cfg.loss.anc > 0:
            anchors = anchor_maps(batch["points"], batch["sigma"], *clean["grid"])
            terms["anc"] = sum(anchor_loss(v["attention_scores"], anchors) for v in views) / len(views)
        if cfg.loss.kc > 0:
            terms["kc"] = sum(knowledge_consistency_loss(v["logits"], v["au_logits"], prior, cfg.prior.beta,
                                                         cfg.prior.tau, cfg.prior.uniform)
                              for v in views) / len(views)
        if cfg.loss.inv > 0:
            similarity = F.cosine_similarity(clean["tokens"].float(), perturbed["tokens"].float().detach(), dim=-1)
            mask = batch["au_mask"]
            stability = (((1 - similarity) * mask).sum(1) / mask.sum(1).clamp(min=1.0)).mean()
            terms["inv"] = self.alignment(clean, perturbed, batch) + stability
        total = sum(value if key == "ce" else cfg.loss[key] * value for key, value in terms.items())
        return total, {key: float(value.detach()) for key, value in terms.items()}
