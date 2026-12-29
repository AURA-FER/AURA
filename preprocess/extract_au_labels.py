import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aura.constants import AUS, IMAGENET_MEAN, IMAGENET_STD, OPENGRAPHAU_OUTPUTS


class ImageList(Dataset):
    def __init__(self, folder, names):
        self.folder = folder
        self.names = names
        self.transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                                    T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        return self.transform(Image.open(self.folder / self.names[index]).convert("RGB"))


def load_detector(repository, checkpoint, stage, backbone, device):
    sys.path.insert(0, str(repository))
    os.chdir(repository)
    if stage == 1:
        from model.ANFL import MEFARG
    else:
        from model.MEFL import MEFARG
    network = MEFARG(num_main_classes=27, num_sub_classes=14, backbone=backbone)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    network.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return network.to(device).eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--root", default="data")
    parser.add_argument("--repository", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=2)
    parser.add_argument("--backbone", default="swin_transformer_base")
    parser.add_argument("--name", default="opengraphau")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = load_detector(Path(args.repository).resolve(), Path(args.checkpoint).resolve(), args.stage,
                             args.backbone, device)
    columns = [OPENGRAPHAU_OUTPUTS.index(au) for au in AUS]
    for name in args.datasets:
        names = pd.read_csv(root / name / "train.csv")["image"].tolist()
        loader = DataLoader(ImageList(root / name / "aligned", names), batch_size=64)
        outputs = [detector(images.to(device)).float().cpu() for images in tqdm(loader, desc=name)]
        probabilities = torch.cat(outputs)[:, columns].clamp(0, 1).numpy()
        np.savez_compressed(root / name / "signals" / f"au_{args.name}.npz", names=np.array(names),
                            probabilities=probabilities, aus=np.array(AUS))


if __name__ == "__main__":
    main()
