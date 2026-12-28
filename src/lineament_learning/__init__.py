"""
LineamentLearning v3 — PyTorch Dense Segmentation & Structural Geophysics Package.
"""

__version__ = "3.0.0"

from .geophysics import (
    robust_normalize_layer,
    robust_normalize_stack,
    horizontal_gradients,
    first_vertical_derivative,
    tilt_derivative,
    analytic_signal,
    multi_azimuth_hillshade,
    build_geophysical_feature_stack,
)
from .io_utils import (
    GeoscienceScene,
    load_geoscience_scene,
    save_scene_npz,
    generate_synthetic_geophysical_scene,
)
from .models import LineamentResUNet, RotateNetTorch
from .losses import SoftCLDiceLoss, MaskedFocalTverskyLoss, LineamentMultiTaskLoss
from .dataset import make_spatial_block_split, augment_tile_jointly, TiledLineamentDataset
from .engine import predict_full_scene, save_checkpoint, load_checkpoint, train_lineament_model
from .vectorize import (
    LineamentFeature,
    hysteresis_threshold,
    zhang_suen_skeletonize,
    trace_skeleton_polylines,
    vectorize_probability_map,
    export_lineaments_geojson,
)
from .metrics import (
    compute_buffer_lineament_metrics,
    compute_strike_rose_histogram,
    compute_strike_rose_similarity,
)

__all__ = [
    "__version__",
    "robust_normalize_layer",
    "robust_normalize_stack",
    "horizontal_gradients",
    "first_vertical_derivative",
    "tilt_derivative",
    "analytic_signal",
    "multi_azimuth_hillshade",
    "build_geophysical_feature_stack",
    "GeoscienceScene",
    "load_geoscience_scene",
    "save_scene_npz",
    "generate_synthetic_geophysical_scene",
    "LineamentResUNet",
    "RotateNetTorch",
    "SoftCLDiceLoss",
    "MaskedFocalTverskyLoss",
    "LineamentMultiTaskLoss",
    "make_spatial_block_split",
    "augment_tile_jointly",
    "TiledLineamentDataset",
    "predict_full_scene",
    "save_checkpoint",
    "load_checkpoint",
    "train_lineament_model",
    "LineamentFeature",
    "hysteresis_threshold",
    "zhang_suen_skeletonize",
    "trace_skeleton_polylines",
    "vectorize_probability_map",
    "export_lineaments_geojson",
    "compute_buffer_lineament_metrics",
    "compute_strike_rose_histogram",
    "compute_strike_rose_similarity",
]
