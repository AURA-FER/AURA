import torch
from torch import nn
from torchvision import models


class ResNetBackbone(nn.Module):
    def __init__(self, name, weights=None):
        super().__init__()
        network = getattr(models, name)(weights=None)
        if weights:
            checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
            state = checkpoint.get("state_dict", checkpoint)
            state = {k.removeprefix("module."): v for k, v in state.items()}
            state = {k: v for k, v in state.items() if not k.startswith("fc.")}
            missing, _ = network.load_state_dict(state, strict=False)
            missing = [k for k in missing if not k.startswith("fc.") and not k.endswith("num_batches_tracked")]
            if missing:
                raise RuntimeError(f"missing backbone weights: {missing[:5]}")
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4
        self.global_dim = network.fc.in_features
        self.token_dim = self.global_dim // 2

    def forward(self, x, perturb=None):
        x = self.layer1(self.stem(x))
        if perturb is not None:
            x = perturb(x)
        x = self.layer2(x)
        if perturb is not None:
            x = perturb(x)
        dense = self.layer3(x)
        pooled = self.layer4(dense).mean((2, 3))
        return dense, pooled
