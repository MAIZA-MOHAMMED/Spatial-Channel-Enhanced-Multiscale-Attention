"""
SCEMA: Spatial-Channel Enhanced Multiscale Attention.

Implements the module exactly as written in the paper
"Efficient Multiscale Attention with Spatial-Channel Reconstruction for
Lightweight Object Detection":

    Left branch  (Feature Refinement, FR):
        1x1 conv -> SRU (Eqs. 2-5) -> CBAM spatial attention (Eq. 10)
                 -> CRU (Eqs. 6-8) -> CBAM channel attention (Eq. 9)  = Y
    Right branch (Cross-Spatial Learning, CSL, EMA-style; Eqs. 11-14):
        X -> G groups -> attention map A in R^{G x H x W}
    Fusion (Eq. 1):
        X_out = (X + phi(Y)) (x) A      (A_g broadcast over the C/G channels of group g)

SRU / CRU follow the official SCConv layout (Li et al., CVPR 2023) and the CSL
branch follows the official EMA layout (Ouyang et al., ICASSP 2023).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn_groups(channels, max_groups=16):
    """Largest divisor of `channels` that is <= max_groups (GroupNorm needs divisibility)."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


# --------------------------------------------------------------------------- #
# CBAM operators (Eqs. 9-10)
# --------------------------------------------------------------------------- #
class ChannelAttention(nn.Module):
    """CBAM channel attention, Eq. (9): M_c = sigma(MLP(Avg) + MLP(Max)); F' = M_c * F."""

    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        hidden = max(in_channels // reduction_ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, 1, bias=False),
        )

    def forward(self, x):
        m = torch.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))
        return x * m


class SpatialAttention(nn.Module):
    """CBAM spatial attention, Eq. (10): M_s = sigma(f7x7([AvgPool_c; MaxPool_c])); F' = M_s * F."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        m = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * m


# --------------------------------------------------------------------------- #
# SRU (Eqs. 2-5)
# --------------------------------------------------------------------------- #
class SpatialReconstructionUnit(nn.Module):
    """
    Spatial Reconstruction Unit (SCConv).

    GN scale factors gamma_i / sum_j gamma_j weight the normalised features, a sigmoid
    maps them to (0, 1) and Gate() splits them with threshold tau into informative (W1)
    and non-informative (W2) weights. As in the official SCConv code, the gate keeps the
    soft value on the side where the weight is kept, so gradients reach the GN scale:
        W1 = 1 if w >= tau else w        W2 = 0 if w >= tau else w
    Cross-reconstruction then exchanges channel halves (Eq. 5).
    """

    def __init__(self, channels, group_num=16, threshold=0.5):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError(f"SRU needs an even number of channels, got {channels}")
        self.threshold = threshold
        self.gn = nn.GroupNorm(_gn_groups(channels, group_num), channels)

    def forward(self, x):
        x_norm = self.gn(x)
        w_gamma = self.gn.weight / torch.sum(self.gn.weight)          # Eq. (3): gamma_i / sum_j gamma_j
        w = torch.sigmoid(x_norm * w_gamma.view(1, -1, 1, 1))
        informative = w >= self.threshold
        w1 = torch.where(informative, torch.ones_like(w), w)
        w2 = torch.where(informative, torch.zeros_like(w), w)
        x1, x2 = w1 * x, w2 * x                                        # Eq. (4)

        x11, x12 = torch.chunk(x1, 2, dim=1)
        x21, x22 = torch.chunk(x2, 2, dim=1)
        z1 = x11 + x22                                                 # Eq. (5)
        z2 = x21 + x12
        return torch.cat([z1, z2], dim=1)


# --------------------------------------------------------------------------- #
# CRU (Eqs. 6-8)
# --------------------------------------------------------------------------- #
class ChannelReconstructionUnit(nn.Module):
    """
    Channel Reconstruction Unit (SCConv): split (alpha, 1-alpha), squeeze by r,
    transform (grouped 3x3 + pointwise on the upper part, pointwise + reuse on the
    lower part), then fuse with channel-wise softmax weights beta_1, beta_2 (Eq. 8).
    """

    def __init__(self, channels, alpha=0.5, compression_ratio=2, groups=2, kernel_size=3):
        super().__init__()
        self.up_c = int(alpha * channels)
        self.low_c = channels - self.up_c
        up_s = self.up_c // compression_ratio
        low_s = self.low_c // compression_ratio
        if up_s < 1 or low_s < 1:
            raise ValueError(f"CRU: too few channels ({channels}) for alpha={alpha}, r={compression_ratio}")

        self.squeeze1 = nn.Conv2d(self.up_c, up_s, 1, bias=False)
        self.squeeze2 = nn.Conv2d(self.low_c, low_s, 1, bias=False)
        # upper branch: Y1 = M^G X_up + M^P1 X_up
        self.gwc = nn.Conv2d(up_s, channels, kernel_size, padding=kernel_size // 2, groups=groups)
        self.pwc1 = nn.Conv2d(up_s, channels, 1, bias=False)
        # lower branch: Y2 = [M^P2 X_low ; X_low]
        self.pwc2 = nn.Conv2d(low_s, channels - low_s, 1, bias=False)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x_up, x_low = torch.split(x, [self.up_c, self.low_c], dim=1)
        x_up, x_low = self.squeeze1(x_up), self.squeeze2(x_low)
        y1 = self.gwc(x_up) + self.pwc1(x_up)
        y2 = torch.cat([self.pwc2(x_low), x_low], dim=1)               # both have C channels

        s = torch.stack([self.gap(y1), self.gap(y2)], dim=0)           # S_1, S_2
        beta = torch.softmax(s, dim=0)                                 # beta_1, beta_2 (Eq. 8)
        return beta[0] * y1 + beta[1] * y2


# --------------------------------------------------------------------------- #
# CSL (Eqs. 11-14), EMA-style
# --------------------------------------------------------------------------- #
class CrossSpatialLearning(nn.Module):
    """
    Cross-Spatial Learning branch. Returns the attention map A in R^{B x G x H x W}
    (one H x W map per group, Eq. 14), NOT the re-weighted feature; the re-weighting is
    done by SCEMA (Eq. 1).
    """

    def __init__(self, channels, groups=8):
        super().__init__()
        if channels % groups != 0:
            raise ValueError(f"CSL: channels ({channels}) must be divisible by groups ({groups})")
        self.groups = groups
        cg = channels // groups
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))                  # Eq. (11), z^H
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))                  # Eq. (11), z^W
        self.agp = nn.AdaptiveAvgPool2d(1)
        self.conv1x1 = nn.Conv2d(cg, cg, 1)                            # shared 1x1 conv
        self.conv3x3 = nn.Conv2d(cg, cg, 3, padding=1)                 # Eq. (13)
        self.gn = nn.GroupNorm(cg, cg)                                 # Eq. (12)

    def forward(self, x):
        b, c, h, w = x.shape
        g = self.groups
        xg = x.reshape(b * g, c // g, h, w)

        # path 1: coordinate-style 1x1 path, Eq. (12)
        x_h = self.pool_h(xg)                                          # (bg, cg, h, 1)
        x_w = self.pool_w(xg).permute(0, 1, 3, 2)                      # (bg, cg, w, 1)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(xg * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        # path 2: 3x3 path, Eq. (13)
        x2 = self.conv3x3(xg)

        # cross-spatial learning, Eq. (14)
        a1 = F.softmax(self.agp(x1).reshape(b * g, 1, -1), dim=-1)     # (bg, 1, cg)
        a2 = F.softmax(self.agp(x2).reshape(b * g, 1, -1), dim=-1)
        flat1 = x1.reshape(b * g, c // g, -1)                          # (bg, cg, hw)
        flat2 = x2.reshape(b * g, c // g, -1)
        a = torch.matmul(a1, flat2) + torch.matmul(a2, flat1)          # (bg, 1, hw)
        return torch.sigmoid(a).reshape(b, g, h, w)


# --------------------------------------------------------------------------- #
# SCEMA (Eq. 1)
# --------------------------------------------------------------------------- #
class FeatureRefinement(nn.Module):
    """
    Left branch (FR): conv1x1 -> SRU -> spatial att. -> CRU -> channel att.  (= Y).
    Flags switch individual operators to identity for the ablations of Table 3:
    `scconv=False` removes SRU+CRU, `cbam=False` removes both CBAM operators.
    """

    def __init__(self, channels, reduction_ratio=16, alpha=0.5, compression_ratio=2,
                 kernel_size=3, cru_groups=2, threshold=0.5, scconv=True, cbam=True):
        super().__init__()
        self.conv_in = nn.Conv2d(channels, channels, 1)
        self.sru = SpatialReconstructionUnit(channels, threshold=threshold) if scconv else nn.Identity()
        self.spatial_att = SpatialAttention(kernel_size=7) if cbam else nn.Identity()
        self.cru = (ChannelReconstructionUnit(channels, alpha, compression_ratio, cru_groups, kernel_size)
                    if scconv else nn.Identity())
        self.channel_att = ChannelAttention(channels, reduction_ratio) if cbam else nn.Identity()

    def forward(self, x):
        y = self.spatial_att(self.sru(self.conv_in(x)))
        return self.channel_att(self.cru(y))


class SCEMA(nn.Module):
    """
    Spatial-Channel Enhanced Multiscale Attention.

        Y     = CA(CRU(SA(SRU(conv1x1(X)))))                 (left branch, FR)
        A     = CSL(X)                                        (right branch)
        X_out = (X + phi(Y)) (x) A                            (Eq. 1)

    Args:
        channels:          C (must be even, divisible by `groups`).
        reduction_ratio:   CBAM MLP reduction ratio (16).
        alpha, compression_ratio, cru_groups, kernel_size: CRU settings (0.5, 2, 2, 3).
        groups:            number of CSL groups G (8).
        threshold:         SRU gate threshold tau (0.5).
    """

    def __init__(self, channels, reduction_ratio=16, alpha=0.5, compression_ratio=2,
                 groups=8, kernel_size=3, cru_groups=2, threshold=0.5,
                 scconv=True, csl=True, cbam=True):
        super().__init__()
        self.groups = groups
        self.use_csl = csl
        self.fr = FeatureRefinement(channels, reduction_ratio, alpha, compression_ratio,
                                    kernel_size, cru_groups, threshold, scconv, cbam)
        self.phi = nn.Conv2d(channels, channels, 1)
        self.csl = CrossSpatialLearning(channels, groups) if csl else None

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.fr(x)
        out = x + self.phi(y)                                          # X + phi(Y)
        if self.csl is None:                                           # CSL removed (ablation)
            return out
        a = self.csl(x)                                                # (B, G, H, W)
        out = out.reshape(b, self.groups, c // self.groups, h, w) * a.unsqueeze(2)   # Eq. (1)
        return out.reshape(b, c, h, w)
