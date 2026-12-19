"""Evaluate a trained checkpoint on the TEST split (mAP@50 reported in the paper)."""
import argparse
from models.register import register
register()
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--device", default="0")
a = ap.parse_args()
m = YOLO(a.weights).val(data=a.data, split=a.split, imgsz=640, device=a.device)
print(f"mAP@50 = {100 * m.box.map50:.2f}  mAP@50-95 = {100 * m.box.map:.2f}")
