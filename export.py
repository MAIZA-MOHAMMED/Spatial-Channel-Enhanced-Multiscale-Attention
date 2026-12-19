"""Export a trained checkpoint (e.g. onnx / torchscript). No latency or on-device claim is made in the paper."""
import argparse
from models.register import register
register()
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--format", default="onnx")
a = ap.parse_args()
print(YOLO(a.weights).export(format=a.format, imgsz=640))
