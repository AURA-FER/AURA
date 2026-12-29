import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from facexlib.detection import init_detection_model
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aura.anchors import apply_transform, similarity_transform
from aura.constants import ALIGN_TEMPLATE


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", image)[1].tofile(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--root", default="data")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()
    detector = init_detection_model("retinaface_resnet50", half=False)
    for name in args.datasets:
        root = Path(args.root) / name
        tables = [pd.read_csv(root / f"{s}.csv") for s in ("train", "val", "test") if (root / f"{s}.csv").exists()]
        table = pd.concat(tables, ignore_index=True)
        points, detected = np.repeat(ALIGN_TEMPLATE[None], len(table), 0), np.zeros(len(table), dtype=bool)
        for index, row in enumerate(tqdm(table.itertuples(), total=len(table), desc=name)):
            image = read_image(root / "raw" / row.raw)
            faces = detector.detect_faces(image, args.threshold)
            if len(faces):
                areas = (faces[:, 2] - faces[:, 0]) * (faces[:, 3] - faces[:, 1])
                landmarks = faces[areas.argmax(), 5:15].reshape(5, 2)
                matrix = similarity_transform(landmarks, ALIGN_TEMPLATE * args.size)
                aligned = cv2.warpAffine(image, matrix, (args.size, args.size), flags=cv2.INTER_LINEAR)
                points[index] = apply_transform(matrix, landmarks) / args.size
                detected[index] = True
            else:
                aligned = cv2.resize(image, (args.size, args.size), interpolation=cv2.INTER_LINEAR)
            write_image(root / "aligned" / row.image, aligned)
        (root / "signals").mkdir(exist_ok=True)
        np.savez_compressed(root / "signals" / "alignment.npz", names=table["image"].to_numpy(dtype=str),
                            points=points, detected=detected)
        print(name, f"faces without detection: {100 * (1 - detected.mean()):.1f}%")


if __name__ == "__main__":
    main()
