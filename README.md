# AURA

Code for *AURA: Action unit relational anchoring for domain-generalizable facial expression recognition*.

It contains the method, its ERM baseline, the Face Mesh vertex sets, the AU–expression prior, the computation of the anchor maps, and the scripts for Tables 1, 2, 3, 5 and 6.

## Layout

| Path | Content |
|---|---|
| `aura/constants.py` | AU set, vertex sets, FACS prototypes |
| `aura/prior.py`, `aura/anchors.py` | AU–expression prior and AU relation graph, anchor maps |
| `aura/models/` | backbone, style perturbation, AATE, KAR |
| `aura/losses.py`, `aura/swad.py` | training objective with AU-conditional prototypes, SWAD |
| `preprocess/` | manifests, alignment, landmarks, pseudo AU labels |
| `configs/` | the three protocols (`protocol_*.yaml`) and all table rows (`variants.yaml`) |

## Setup

```bash
pip install -r requirements.txt
```

Place the MS-Celeb-1M weights at `weights/resnet18_msceleb.pth` and `weights/resnet50_msceleb.pth`.

## Data

Put each original dataset in `data/<name>/raw`, with `<name>` one of `rafdb`, `ferplus`, `affectnet`, `sfew`, `mma`, `ckplus`, `jaffe`, `fer2013`, `expw`. The expected folder layouts are defined in `preprocess/make_manifests.py`. CK+ and ExpW need a `raw/test_list.txt` with one `image class` pair per line.

```bash
python preprocess/make_manifests.py rafdb ferplus affectnet sfew mma ckplus jaffe fer2013 expw
python preprocess/align_faces.py rafdb ferplus affectnet sfew mma ckplus jaffe fer2013 expw
python preprocess/extract_landmarks.py rafdb ferplus affectnet sfew mma
python preprocess/extract_au_labels.py rafdb ferplus affectnet sfew mma --repository <OpenGraphAU> --checkpoint <weights> --stage <1|2>
```

The last command needs a clone of [OpenGraphAU](https://github.com/lingjivoo/OpenGraphAU) with its dependencies.

Table 6 needs additional inputs:

- a detector retrained without CK+ and RAF-AU: `extract_au_labels.py` with `--name opengraphau_disjoint`
- OpenFace 2.0 or JAA-Net outputs: `import_au_labels.py <dataset> <source> --detector openface|jaanet`
- RAF-AU annotations as a CSV with `label` and AU columns: `build_empirical_prior.py`

## Training and evaluation

```bash
python train.py --config configs/protocol_a.yaml --source rafdb --seed <seed>
python train.py --config configs/protocol_b.yaml --seed <seed>
python train.py --config configs/protocol_c.yaml --holdout sfew --seed <seed>
python evaluate.py runs/protocol_b/aura/rafdb/seed_<seed>
```

`--variant` selects a row of `configs/variants.yaml`, for example `--variant erm`. The test accuracies are written to `metrics.json` in the run folder.

## Tables

```bash
python run_tables.py --tables 1 2 3 5 6 --seeds <s1> <s2> <s3>
python make_tables.py
```

`run_tables.py` trains the missing runs and `make_tables.py` writes `results/table_*.tex`. This repository contains code only, without results.
