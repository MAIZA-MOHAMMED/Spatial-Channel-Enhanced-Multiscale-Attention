"""YOLO-SCEMA: Spatial-Channel Enhanced Multiscale Attention for Ultralytics YOLOv8."""
from .attention import (SpatialReconstructionUnit, ChannelReconstructionUnit, CrossSpatialLearning,
                        FeatureRefinement, SCEMA, ChannelAttention, SpatialAttention)

__all__ = ["SpatialReconstructionUnit", "ChannelReconstructionUnit", "CrossSpatialLearning",
           "FeatureRefinement", "SCEMA", "ChannelAttention", "SpatialAttention"]
