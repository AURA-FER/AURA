import math

import torch
from torch.nn import functional as F

from .swad import SWAD, update_batch_norm


def build_optimizer(cfg, model, steps_per_epoch, epochs):
    groups = model.parameter_groups(cfg.optim.lr_backbone, cfg.optim.lr_head)
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.optim.weight_decay)
    warmup = cfg.optim.warmup_epochs * steps_per_epoch
    total = epochs * steps_per_epoch

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for images, target in loader:
        logits.append(model(images.to(device, non_blocking=True))["logits"].float().cpu())
        labels.append(target)
    return torch.cat(logits), torch.cat(labels)


def accuracy(logits, labels):
    return 100.0 * (logits.argmax(1) == labels).float().mean().item()


def validate(model, loaders, device):
    results = [predict(model, loader, device) for loader in loaders]
    scores = [accuracy(*result) for result in results]
    losses = [F.cross_entropy(*result).item() for result in results]
    return sum(scores) / len(scores), sum(losses) / len(losses)


def fit(cfg, model, objective, train_loader, val_loaders, epochs, device, folder):
    steps_per_epoch = len(train_loader)
    optimizer, scheduler = build_optimizer(cfg, model, steps_per_epoch, epochs)
    amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    swad = SWAD(cfg.swad, folder / "swad") if cfg.swad.enabled else None
    best, history, step = -1.0, [], 0
    for epoch in range(epochs):
        model.train()
        totals = {}
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, enabled=amp):
                clean = model(batch["image"])
                perturbed = model(batch["image"], batch["domain"], perturb=True) if cfg.style.enabled else None
            loss, terms = objective(clean, perturbed, batch, model.prior)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.0) + value / steps_per_epoch
            if swad is not None:
                swad.accumulate(model)
                if step % cfg.swad.interval == 0:
                    swad.close_segment(validate(model, val_loaders, device)[1])
                    model.train()
        score, val_loss = validate(model, val_loaders, device)
        history.append({"epoch": epoch + 1, "val_accuracy": score, "val_loss": val_loss, **totals})
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in history[-1].items()))
        if score > best and swad is None:
            best = score
            torch.save(model.state_dict(), folder / "best.pt")
    if swad is not None:
        if swad.count:
            swad.close_segment(val_loss)
        swad.apply(model)
        update_batch_norm(model, train_loader, device)
        torch.save(model.state_dict(), folder / "best.pt")
    return history
