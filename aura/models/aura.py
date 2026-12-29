import torch
from torch import nn

from .aate import AUTokenEncoder
from .backbone import ResNetBackbone
from .kar import AURelationGraph
from .style import StylePerturbation


class AURA(nn.Module):
    def __init__(self, cfg, prior, adjacency, pretrained=True):
        super().__init__()
        num_classes, num_aus = prior.shape
        self.backbone = ResNetBackbone(cfg.model.backbone, cfg.model.weights if pretrained else None)
        self.style = StylePerturbation(cfg.style.alpha)
        self.use_tokens = cfg.model.tokens
        self.feature_dim = self.backbone.global_dim
        self.register_buffer("prior", prior)
        self.graph = None
        if self.use_tokens:
            self.aate = AUTokenEncoder(num_aus, cfg.model.dim, self.backbone.token_dim, cfg.model.decoder_layers)
            if cfg.model.graph != "none":
                self.graph = AURelationGraph(adjacency, cfg.model.dim, cfg.model.graph_layers,
                                             learned=cfg.model.graph == "learned")
            self.feature_dim += cfg.model.dim
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, images, domains=None, perturb=False):
        style = (lambda x: self.style(x, domains)) if perturb else None
        dense, pooled = self.backbone(images, style)
        output = {}
        feature = pooled
        if self.use_tokens:
            tokens, au_logits, attention, scores = self.aate(dense)
            refined = self.graph(tokens) if self.graph is not None else tokens
            feature = torch.cat([pooled, refined.mean(1)], dim=1)
            output.update(tokens=tokens, au_logits=au_logits, attention=attention, attention_scores=scores,
                          grid=dense.shape[-2:])
        output.update(feature=feature, logits=self.classifier(feature))
        return output

    def parameter_groups(self, lr_backbone, lr_head):
        backbone = list(self.backbone.parameters())
        known = {id(p) for p in backbone}
        head = [p for p in self.parameters() if id(p) not in known]
        return [{"params": backbone, "lr": lr_backbone}, {"params": head, "lr": lr_head}]
