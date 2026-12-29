import shutil
from pathlib import Path

import torch


class SWAD:
    def __init__(self, cfg, folder):
        self.converge = cfg.converge
        self.tolerance = cfg.tolerance
        self.ratio = cfg.ratio
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.losses = []
        self.reset()

    def reset(self):
        self.count = 0
        self.average = None

    @torch.no_grad()
    def accumulate(self, model):
        self.count += 1
        state = {k: v for k, v in model.state_dict().items() if v.is_floating_point()}
        if self.average is None:
            self.average = {k: v.detach().clone() for k, v in state.items()}
            return
        for key, value in state.items():
            self.average[key].lerp_(value.detach(), 1.0 / self.count)

    def close_segment(self, loss):
        torch.save({"average": {k: v.cpu() for k, v in self.average.items()}, "count": self.count},
                   self.folder / f"{len(self.losses):05d}.pt")
        self.losses.append(loss)
        self.reset()

    def window(self):
        losses = self.losses
        for start in range(len(losses) - self.converge + 1):
            segment = losses[start:start + self.converge]
            if losses[start] == min(segment):
                threshold = self.ratio * sum(segment) / len(segment)
                for end in range(start + 1, len(losses)):
                    if min(losses[end:end + self.tolerance]) > threshold:
                        return start, end
                return start, len(losses)
        return len(losses) - 1, len(losses)

    @torch.no_grad()
    def apply(self, model):
        start, end = self.window()
        total, average = 0, None
        for index in range(start, end):
            segment = torch.load(self.folder / f"{index:05d}.pt", map_location="cpu")
            total += segment["count"]
            if average is None:
                average = segment["average"]
                continue
            for key, value in segment["average"].items():
                average[key].lerp_(value, segment["count"] / total)
        model.load_state_dict(average, strict=False)
        shutil.rmtree(self.folder)


@torch.no_grad()
def update_batch_norm(model, loader, device, max_steps=500):
    layers = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [layer.momentum for layer in layers]
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    model.train()
    step = 0
    while step < max_steps:
        for batch in loader:
            model(batch["image"].to(device, non_blocking=True))
            step += 1
            if step >= max_steps:
                break
    for layer, momentum in zip(layers, momenta):
        layer.momentum = momentum
    model.eval()
