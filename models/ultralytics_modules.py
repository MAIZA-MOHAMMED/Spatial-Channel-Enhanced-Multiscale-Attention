"""
Ultralytics-compatible YOLO-SCEMA layers (the model evaluated in the paper).

Layers (all keep the channel count, signature `(c1, c2, ...)` as Ultralytics expects):
    SCEMA         stand-alone SCEMA block (Eq. 1), layers 3 and 10
    CBS_FR        Conv -> FR module (replaces BN) -> SiLU
    CBS_CSL       Conv -> CSL re-weighting (replaces BN) -> SiLU
    Bottleneck_FR Bottleneck whose second conv is replaced by the FR module
    C2f_FR        C2f built from Bottleneck_FR   (layers 5 and 9)
    SPPF_SCEMA    SPPF with cv1 = CBS_FR and cv2 = CBS_CSL   (layer 11)

Ablation variants (Table 3) are selected with the environment variable
SCEMA_VARIANT = full | no_scconv | no_csl | no_cbam | replacement_only
(`replacement_only` = identity in place of SRU/CRU/CBAM/CSL).
"""
import os
import torch
import torch.nn as nn
from ultralytics.nn.modules import Conv
from .attention import SCEMA as _SCEMA, FeatureRefinement, CrossSpatialLearning

_VARIANTS = {
    "full":             dict(scconv=True,  csl=True,  cbam=True),
    "no_scconv":        dict(scconv=False, csl=True,  cbam=True),
    "no_csl":           dict(scconv=True,  csl=False, cbam=True),
    "no_cbam":          dict(scconv=True,  csl=True,  cbam=False),
    "replacement_only": dict(scconv=False, csl=False, cbam=False),
}


def variant():
    name = os.environ.get("SCEMA_VARIANT", "full")
    if name not in _VARIANTS:
        raise ValueError(f"SCEMA_VARIANT must be one of {list(_VARIANTS)}, got {name!r}")
    return _VARIANTS[name]


class SCEMA(_SCEMA):
    def __init__(self, c1, c2=None, groups=8):
        assert c2 in (None, c1), "SCEMA keeps the channel count"
        super().__init__(c1, groups=groups, **variant())


class _FR(nn.Module):
    """FR module with residual and output projection: X + phi(Y)."""

    def __init__(self, c):
        super().__init__()
        v = variant()
        self.fr = FeatureRefinement(c, scconv=v["scconv"], cbam=v["cbam"])
        self.phi = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x + self.phi(self.fr(x))


class _CSLGate(nn.Module):
    """CSL attention map A applied group-wise to the features (identity if CSL removed)."""

    def __init__(self, c, groups=8):
        super().__init__()
        self.groups = groups
        self.csl = CrossSpatialLearning(c, groups) if variant()["csl"] else None

    def forward(self, x):
        if self.csl is None:
            return x
        b, c, h, w = x.shape
        a = self.csl(x)
        return (x.reshape(b, self.groups, c // self.groups, h, w) * a.unsqueeze(2)).reshape(b, c, h, w)


class CBS_FR(nn.Module):
    """Conv -> FR (replaces BN) -> SiLU."""

    def __init__(self, c1, c2, k=1, s=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.fr = _FR(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.fr(self.conv(x)))


class CBS_CSL(nn.Module):
    """Conv -> CSL (replaces BN) -> SiLU."""

    def __init__(self, c1, c2, k=1, s=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.csl = _CSLGate(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.csl(self.conv(x)))


class Bottleneck_FR(nn.Module):
    """Bottleneck: first conv unchanged, second conv replaced by the FR module."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = _FR(c_) if c_ == c2 else nn.Sequential(nn.Conv2d(c_, c2, 1, bias=False), _FR(c2))
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f_FR(nn.Module):
    """C2f with Bottleneck_FR blocks."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_FR(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF_SCEMA(nn.Module):
    """SPPF with cv1 = CBS_FR and cv2 = CBS_CSL."""

    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = CBS_FR(c1, c_, 1, 1)
        self.cv2 = CBS_CSL(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))
