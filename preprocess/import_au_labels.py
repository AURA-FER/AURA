import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aura.constants import AUS


def read_openface(folder, names):
    values = np.full((len(names), len(AUS)), np.nan, dtype=np.float32)
    for index, name in enumerate(names):
        path = folder / Path(name).with_suffix(".csv")
        if not path.exists():
            continue
        table = pd.read_csv(path, skipinitialspace=True)
        for k, au in enumerate(AUS):
            column = f"AU{int(au[2:]):02d}_c"
            if column in table and len(table):
                values[index, k] = table[column].iloc[0]
    return values


def read_table(path, names):
    table = pd.read_csv(path).set_index("image")
    return table.reindex(index=names, columns=AUS).to_numpy(dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("source")
    parser.add_argument("--detector", choices=["openface", "jaanet"], required=True)
    parser.add_argument("--root", default="data")
    args = parser.parse_args()
    root = Path(args.root) / args.dataset
    names = pd.read_csv(root / "train.csv")["image"].tolist()
    reader = read_openface if args.detector == "openface" else read_table
    values = reader(Path(args.source), names)
    np.savez_compressed(root / "signals" / f"au_{args.detector}.npz", names=np.array(names), probabilities=values,
                        aus=np.array(AUS))
    print("missing AUs:", [au for k, au in enumerate(AUS) if np.isnan(values[:, k]).all()])


if __name__ == "__main__":
    main()
