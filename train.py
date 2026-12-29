import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from aura.config import load_config, to_plain
from aura.constants import AUS, CLASSES
from aura.data import build_eval_loader, build_train_loader
from aura.engine import accuracy, fit, predict
from aura.losses import Objective
from aura.models import AURA
from aura.prior import build_prior


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_domains(cfg, source, holdout):
    if holdout:
        cfg.data.sources = [name for name in cfg.data.domains if name != holdout]
        cfg.data.targets = [holdout]
        return f"to_{holdout}"
    if source:
        cfg.data.sources = [source]
    return "+".join(cfg.data.sources)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", default="aura")
    parser.add_argument("--source")
    parser.add_argument("--holdout")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", default="runs")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, args.variant, args.set)
    setting = resolve_domains(cfg, args.source, args.holdout)
    folder = Path(args.output) / cfg.protocol / args.variant / setting / f"seed_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(to_plain(cfg), sort_keys=False), encoding="utf-8")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, au, labels = build_train_loader(cfg)
    val_loaders = [build_eval_loader(cfg, name, "val") for name in cfg.data.sources]
    prior, adjacency = build_prior(cfg.prior, au, labels)
    model = AURA(cfg, prior, adjacency).to(device)
    objective = Objective(cfg, len(cfg.data.sources), len(CLASSES), len(AUS), model.feature_dim).to(device)

    epochs = cfg.epochs.get(cfg.data.sources[0], cfg.epochs.default) if len(cfg.data.sources) == 1 else cfg.epochs.default
    history = fit(cfg, model, objective, train_loader, val_loaders, epochs, device, folder)
    (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.load_state_dict(torch.load(folder / "best.pt", map_location=device))
    metrics = {name: accuracy(*predict(model, build_eval_loader(cfg, name, "test"), device))
               for name in cfg.data.targets}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
