import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aura.constants import AUS, CLASSES
from aura.prior import data_prior


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("annotations")
    parser.add_argument("--output", default="data/rafau/prior.npz")
    args = parser.parse_args()
    table = pd.read_csv(args.annotations)
    labels = torch.tensor([CLASSES.index(name) for name in table["label"]])
    au = torch.tensor(table.reindex(columns=AUS).fillna(0).to_numpy(dtype=np.float32))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, prior=data_prior(au, labels).numpy(), aus=np.array(AUS), classes=np.array(CLASSES))


if __name__ == "__main__":
    main()
