"""
Register the SCEMA layers with Ultralytics (tested with ultralytics==8.3.200).

Ultralytics resolves layer names from `ultralytics.nn.tasks` globals and decides how to
scale channels from two local frozensets inside `parse_model`. We inject our classes and
re-compile `parse_model` with them added to those sets. Call `register()` once before
`YOLO("configs/yolov8n-scema.yaml")`.
"""
import inspect
import re
import textwrap
from ultralytics.nn import tasks
from .ultralytics_modules import SCEMA, CBS_FR, CBS_CSL, Bottleneck_FR, C2f_FR, SPPF_SCEMA

_DONE = False


def register():
    global _DONE
    if _DONE:
        return
    for cls in (SCEMA, CBS_FR, CBS_CSL, Bottleneck_FR, C2f_FR, SPPF_SCEMA):
        setattr(tasks, cls.__name__, cls)
    src = textwrap.dedent(inspect.getsource(tasks.parse_model))
    src, n1 = re.subn(r"(base_modules = frozenset\(\s*\{)",
                      r"\1 SCEMA, CBS_FR, CBS_CSL, Bottleneck_FR, C2f_FR, SPPF_SCEMA,", src, count=1)
    src, n2 = re.subn(r"(repeat_modules = frozenset\([^{]*\{)", r"\1 C2f_FR,", src, count=1)
    if n1 != 1 or n2 != 1:
        raise RuntimeError("Could not patch ultralytics parse_model; use ultralytics==8.3.200")
    exec(compile(src, "<patched parse_model>", "exec"), tasks.__dict__)
    _DONE = True


def _map_index(i):
    """YOLOv8n layer index -> YOLO-SCEMA layer index (SCEMA inserted at 3 and 10)."""
    if i <= 2:
        return i
    if i <= 8:
        return i + 1
    if i == 9:          # SPPF -> SPPF_SCEMA (layer 11)
        return 11
    return i + 2        # neck/head are shifted by the two inserted layers


def load_coco_weights(yolo, weights="yolov8n.pt"):
    """
    Copy the YOLOv8n COCO weights into a YOLO-SCEMA model with the index shift handled
    explicitly. Only tensors whose (remapped) name and shape match are copied; replaced
    layers (BN/conv replaced by FR/CSL, Bottleneck-FR second conv) and SCEMA sub-modules
    keep their random (default PyTorch) initialisation. Returns (n_copied, n_total).
    """
    from ultralytics import YOLO
    src = YOLO(weights).model.state_dict()
    dst = yolo.model.state_dict()
    out, copied = {}, 0
    for k, v in src.items():
        parts = k.split(".")
        if parts[0] != "model":
            continue
        parts[1] = str(_map_index(int(parts[1])))
        nk = ".".join(parts)
        if nk in dst and dst[nk].shape == v.shape and not nk.startswith(f"model.{len(yolo.model.model)-1}."):
            out[nk] = v
            copied += 1
    dst.update(out)
    yolo.model.load_state_dict(dst)
    return copied, len(dst)
