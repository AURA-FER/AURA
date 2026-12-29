import argparse
import json
from pathlib import Path

import torch

from aura.config import read_yaml, to_config
from aura.constants import AUS, CLASSES
from aura.data import build_eval_loader
from aura.engine import accuracy, predict
from aura.models import AURA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--targets", nargs="*")
    args = parser.parse_args()

    folder = Path(args.run)
    cfg = to_config(read_yaml(folder / "config.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AURA(cfg, torch.zeros(len(CLASSES), len(AUS)), torch.zeros(len(AUS), len(AUS)), pretrained=False)
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu"))
    model.to(device)
    metrics = {name: accuracy(*predict(model, build_eval_loader(cfg, name, "test"), device))
               for name in args.targets or cfg.data.targets}
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
