"""Print parameters and GFLOPs (640x640) of every variant, for comparison with Tables 2 and 3."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.register import register
register()
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

nc = int(sys.argv[1]) if len(sys.argv) > 1 else 12
base = YOLO("yolov8n.yaml"); base.model.yaml["nc"] = nc
print(f"{'model':18s} params(M)  GFLOPs   (nc={nc})")
for v in ["full", "no_scconv", "no_csl", "no_cbam", "replacement_only"]:
    os.environ["SCEMA_VARIANT"] = v
    m = YOLO(os.path.join(os.path.dirname(__file__), "..", "configs", "yolov8n-scema.yaml"))
    print(f"{v:18s} {sum(p.numel() for p in m.model.parameters())/1e6:8.3f} {get_flops(m.model, 640):8.2f}")
