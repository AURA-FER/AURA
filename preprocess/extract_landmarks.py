import argparse
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aura.anchors import apply_transform, mesh_five_points, similarity_transform
from aura.constants import ALIGN_TEMPLATE
from aura.data import read_signal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--root", default="data")
    args = parser.parse_args()
    for name in args.datasets:
        root = Path(args.root) / name
        names = pd.read_csv(root / "train.csv")["image"].tolist()
        meshes = np.zeros((len(names), 478, 2))
        detected = np.zeros(len(names), dtype=bool)
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as mesh:
            for index, image in enumerate(tqdm(names, desc=name)):
                result = mesh.process(np.array(Image.open(root / "aligned" / image).convert("RGB")))
                if result.multi_face_landmarks:
                    meshes[index] = [(p.x, p.y) for p in result.multi_face_landmarks[0].landmark]
                    detected[index] = True
        template = np.mean([apply_transform(similarity_transform(mesh_five_points(m), ALIGN_TEMPLATE), m)
                            for m in meshes[detected]], axis=0)
        five_points = read_signal(root / "signals" / "alignment.npz", names, "points")
        for index in np.flatnonzero(~detected):
            matrix = similarity_transform(mesh_five_points(template), five_points[index])
            meshes[index] = apply_transform(matrix, template)
        np.savez_compressed(root / "signals" / "landmarks.npz", names=np.array(names),
                            points=meshes.astype(np.float32), detected=detected)
        print(name, f"Face Mesh failures: {100 * (1 - detected.mean()):.1f}%")


if __name__ == "__main__":
    main()
