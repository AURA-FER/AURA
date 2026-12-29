import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aura.constants import CLASSES, NEUTRAL

ALIASES = {"angry": "anger", "happy": "happiness", "sad": "sadness", "surprised": "surprise"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def class_index(name):
    name = name.strip().lower()
    return CLASSES.index(ALIASES.get(name, name))


def from_folders(raw, splits):
    rows = []
    for split, folder in splits.items():
        for directory in sorted(p for p in (raw / folder).iterdir() if p.is_dir()):
            label = class_index(directory.name)
            rows += [(p.relative_to(raw).as_posix(), label, split) for p in sorted(directory.iterdir())
                     if p.suffix.lower() in IMAGE_SUFFIXES]
    return rows


def from_list(raw):
    rows = []
    for line in (raw / "test_list.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            image, label = line.rsplit(maxsplit=1)
            rows.append((image, class_index(label), "test"))
    return rows


def rafdb(raw):
    order = ["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"]
    rows = []
    for line in (raw / "EmoLabel" / "list_patition_label.txt").read_text().splitlines():
        if line.strip():
            name, code = line.split()
            image = f"Image/aligned/{Path(name).stem}_aligned.jpg"
            rows.append((image, CLASSES.index(order[int(code) - 1]), name.split("_")[0]))
    return rows


def save_pixels(raw, table, selected):
    (raw / "images").mkdir(exist_ok=True)
    names = {}
    for index in selected:
        name = f"images/fer{index:07d}.png"
        pixels = np.array(table["pixels"][index].split(), dtype=np.uint8).reshape(48, 48)
        Image.fromarray(pixels).save(raw / name)
        names[index] = name
    return names


def ferplus(raw):
    table = pd.read_csv(raw / "fer2013.csv")
    votes = pd.read_csv(raw / "fer2013new.csv")
    labels = votes[CLASSES].to_numpy().argmax(1)
    splits = {"Training": "train", "PrivateTest": "test"}
    selected = [i for i, usage in enumerate(votes["Usage"]) if usage in splits]
    names = save_pixels(raw, table, selected)
    return [(names[i], int(labels[i]), splits[votes["Usage"][i]]) for i in selected]


def fer2013(raw):
    table = pd.read_csv(raw / "fer2013.csv")
    selected = [i for i, usage in enumerate(table["Usage"]) if usage.strip() == "PrivateTest"]
    names = save_pixels(raw, table, selected)
    return [(names[i], int(table["emotion"][i]), "test") for i in selected]


def affectnet(raw):
    order = ["neutral", "happiness", "sadness", "surprise", "fear", "disgust", "anger"]
    rows = []
    for folder, split in (("train_set", "train"), ("val_set", "test")):
        for path in sorted((raw / folder / "images").iterdir()):
            code = int(np.load(raw / folder / "annotations" / f"{path.stem}_exp.npy"))
            if code < len(order):
                rows.append((path.relative_to(raw).as_posix(), CLASSES.index(order[code]), split))
    return rows


def jaffe(raw):
    codes = {"AN": "anger", "DI": "disgust", "FE": "fear", "HA": "happiness", "NE": "neutral",
             "SA": "sadness", "SU": "surprise"}
    return [(p.name, CLASSES.index(codes[p.name.split(".")[1][:2]]), "test")
            for p in sorted(raw.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]


PARSERS = {
    "rafdb": rafdb,
    "ferplus": ferplus,
    "affectnet": affectnet,
    "sfew": lambda raw: from_folders(raw, {"train": "Train", "test": "Val"}),
    "mma": lambda raw: from_folders(raw, {"train": "train", "test": "test"}),
    "ckplus": from_list,
    "jaffe": jaffe,
    "fer2013": fer2013,
    "expw": from_list,
}


def split_validation(table, ratio=0.1):
    digest = table["raw"].map(lambda name: hashlib.sha1(name.encode("utf-8")).hexdigest())
    rank = digest.groupby(table["label"]).rank(method="first")
    size = table.groupby("label")["label"].transform("size")
    return rank <= (size * ratio).round()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=sorted(PARSERS))
    parser.add_argument("--root", default="data")
    args = parser.parse_args()
    for name in args.datasets:
        root = Path(args.root) / name
        table = pd.DataFrame(PARSERS[name](root / "raw"), columns=["raw", "label", "split"])
        table["image"] = table["raw"].map(lambda path: Path(path).with_suffix(".png").as_posix())
        selected = split_validation(table[table["split"] == "train"])
        table.loc[selected[selected].index, "split"] = "val"
        for split, part in table.groupby("split"):
            part[["image", "raw", "label"]].to_csv(root / f"{split}.csv", index=False)
        print(name, table["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
