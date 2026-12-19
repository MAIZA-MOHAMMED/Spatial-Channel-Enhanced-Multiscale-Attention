# YOLO-SCEMA

Official code for **"Efficient Multiscale Attention with Spatial–Channel Reconstruction for Lightweight Object Detection"**
(M. Maiza, C. Cherif, S. Chouraqui, A. Taleb-Ahmed).

SCEMA couples a spatial–channel reconstruction branch (SRU/CRU of SCConv + CBAM operators) with an EMA-style cross-spatial learning branch.
The branches are fused by multiplicative gating, as in Eq. (1) of the paper:

    X_out = (X + phi(Y)) ⊗ A          (A_g broadcast over the C/G channels of group g)

`models/attention.py` implements exactly this (`SCEMA.forward`). YOLO-SCEMA is built on **Ultralytics 8.3** (the version used in the paper).

## Install
```bash
pip install -r requirements.txt
```

## Usage
```bash
# train with the paper protocol (640, 300 epochs, batch 8, SGD 0.01, cosine, 3 warm-up, seed 0, COCO init)
python train.py --data datasets/exdark.yaml
# ablations of Table 3: --variant no_scconv | no_csl | no_cbam | replacement_only
python val.py --weights runs/detect/scema_full_seed0/weights/last.pt --data datasets/exdark.yaml --split test
python tools/count_params.py 12        # parameters / GFLOPs of every variant
```

Layer placement (Fig. 2): stand-alone SCEMA at layers 3 and 10, `C2f_FR` (Bottleneck-FR) at layers 5 and 9, `SPPF_SCEMA` at layer 11; neck and head unchanged (`configs/yolov8n-scema.yaml`).
COCO weights are copied with an explicit layer-index map (`models/register.py: load_coco_weights`); replaced layers and SCEMA sub-modules are randomly initialised.

## Datasets
`datasets/*.yaml` for ExDark (custom re-split, lists in `splits/`), VisDrone2019 (test = test-dev, 1,610 images) and FYP.
FYP is version 6 of the Roboflow project *FYP Vehicle Detection* (1,638 images: 1,350 / 270 / 18; 9 classes). Its test split has only 18 images, so FYP results are indicative only.

## Results reported in the paper (single runs, seed 0, mAP@50 %)
| Model | ExDark | VisDrone2019 | FYP | Params (M) | GFLOPs |
|---|---|---|---|---|---|
| YOLOv8n | 69.07 | 31.74 | 68.01 | 3.01 | 8.1 |
| YOLOv12n | 75.94 | 34.65 | 68.95 | 2.56 | 6.3 |
| YOLO-SCEMA | 76.44 | 34.98 | 69.51 | 1.90 | 7.4 |

Margins over YOLOv12n are small (0.33–0.56 pp), results are single runs, GFLOPs are higher than YOLOv11n/YOLOv12n, and no latency was measured. See the paper's limitations.

## Reproducibility status
- `tools/count_params.py` on this configuration currently gives **3.27 M params / 8.72 GFLOPs** (full) and 3.05 M / 8.16 G (replacement-only), against **1.90 M / 7.4 G** and 1.86 M / 7.0 G in the paper (YOLOv8n with 12 classes: 3.01 M / 8.2 G, matching the paper). The configuration here therefore does not yet reproduce the paper's complexity figures.
- Code revision used for Tables 2 and 3: _fill in the commit hash / release tag here._

## Citation / License
MIT, see `LICENSE`.
