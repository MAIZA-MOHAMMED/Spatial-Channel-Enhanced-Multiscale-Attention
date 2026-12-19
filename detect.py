"""Run inference with a trained YOLO-SCEMA checkpoint."""
import argparse
from models.register import register
register()
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--source", required=True)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--device", default="0")
a = ap.parse_args()
YOLO(a.weights).predict(a.source, imgsz=640, conf=a.conf, device=a.device, save=True)
