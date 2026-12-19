"""Train YOLO-SCEMA with the protocol of the paper (Section 4.1)."""
import argparse
from models.register import register, load_coco_weights
register()
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset yaml, e.g. datasets/exdark.yaml")
    ap.add_argument("--cfg", default="configs/yolov8n-scema.yaml")
    ap.add_argument("--weights", default="yolov8n.pt", help="COCO checkpoint used for initialisation ('' = none)")
    ap.add_argument("--variant", default="full",
                    help="full | no_scconv | no_csl | no_cbam | replacement_only (Table 3)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    import os
    os.environ["SCEMA_VARIANT"] = a.variant
    model = YOLO(a.cfg)
    if a.weights:
        n, tot = load_coco_weights(model, a.weights)
        print(f"Initialised {n}/{tot} tensors from {a.weights}; the rest are randomly initialised.")
    model.train(data=a.data, epochs=a.epochs, imgsz=640, batch=a.batch, seed=a.seed,
                optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=5e-4,
                cos_lr=True, warmup_epochs=3, pretrained=False, device=a.device,
                name=a.name or f"scema_{a.variant}_seed{a.seed}")


if __name__ == "__main__":
    main()
