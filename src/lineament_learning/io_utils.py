"""
Unified Geoscience Dataset I/O & Synthetic Geophysical Fault-Field Benchmark Generator.

Supports loading LineamentLearning scenes from:
- Legacy MATLAB .mat (v7 scipy.io and v7.3 h5py)
- NumPy .npz archives
- HDF5 .h5 / .hdf5 (flat or mat_converter grouped structure)
- Zarr stores (.zarr)
- Multi-band GeoTIFF (.tif / .tiff) via rasterio when installed (preserves CRS + affine transform!)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter


@dataclass
class GeoscienceScene:
    """In-memory representation of a multi-layer geoscience survey grid."""

    layers: np.ndarray                         # (C, H, W) float32 raw geophysical grids
    valid_mask: np.ndarray                     # (H, W) bool
    label_mask: Optional[np.ndarray] = None    # (H, W) float32 binary/soft lineament target
    orientation_rad: Optional[np.ndarray] = None  # (H, W) float32 strike angle in [0, pi)
    train_mask: Optional[np.ndarray] = None    # (H, W) bool
    test_mask: Optional[np.ndarray] = None     # (H, W) bool
    layer_names: List[str] = field(default_factory=list)
    crs: Optional[str] = None                  # WKT / EPSG string when loaded from GeoTIFF
    transform: Optional[Tuple[float, ...]] = None  # 6-tuple affine (a, b, c, d, e, f)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape_hw(self) -> Tuple[int, int]:
        return int(self.layers.shape[1]), int(self.layers.shape[2])

    @property
    def num_channels(self) -> int:
        return int(self.layers.shape[0])


def _dict_to_scene(data: Dict[str, np.ndarray], source: str = "") -> GeoscienceScene:
    """Convert a LineamentLearning .mat / .npz / .h5 dictionary to GeoscienceScene."""
    if "layers" in data and data["layers"].ndim == 3:
        layers = np.asarray(data["layers"], dtype=np.float32)
        layer_names = [f"layer_{i+1}" for i in range(layers.shape[0])]
    else:
        # Legacy I1..I8 convention (supports arbitrary I1..Ik)
        keys = sorted(
            [k for k in data.keys() if k.startswith("I") and k[1:].isdigit()],
            key=lambda k: int(k[1:]),
        )
        if not keys:
            raise ValueError(f"No 'layers' or 'I1..In' arrays found in {source}")
        layers = np.stack([np.asarray(data[k], dtype=np.float32) for k in keys], axis=0)
        layer_names = keys

    H, W = layers.shape[1], layers.shape[2]
    if "valid_mask" in data:
        valid_mask = np.asarray(data["valid_mask"]).astype(bool)
    elif "mask" in data:
        valid_mask = np.asarray(data["mask"]) > 0
    else:
        valid_mask = np.all(np.isfinite(layers), axis=0)

    label_mask = None
    if "label_mask" in data:
        label_mask = (np.asarray(data["label_mask"], dtype=np.float32) > 0).astype(np.float32)
    elif "output" in data:
        label_mask = (np.asarray(data["output"], dtype=np.float32) > 0).astype(np.float32)

    orientation_rad = None
    if "orientation_rad" in data:
        orientation_rad = np.asarray(data["orientation_rad"], dtype=np.float32)
    elif "DEGREES" in data:
        deg = np.asarray(data["DEGREES"], dtype=np.float32)
        # Legacy DEGREES stores radians or degrees; detect range cleanly
        max_abs = float(np.nanmax(np.abs(deg))) if deg.size else 0.0
        orientation_rad = np.deg2rad(deg) % np.pi if max_abs > (2.0 * np.pi + 0.1) else (deg % np.pi)

    train_mask = (np.asarray(data["train_mask"]) > 0) if "train_mask" in data else None
    test_mask = (np.asarray(data["test_mask"]) > 0) if "test_mask" in data else None

    return GeoscienceScene(
        layers=layers,
        valid_mask=valid_mask,
        label_mask=label_mask,
        orientation_rad=orientation_rad,
        train_mask=train_mask,
        test_mask=test_mask,
        layer_names=layer_names,
        metadata={"source": source},
    )


def load_geoscience_scene(path: Union[str, Path], file_format: str = "auto") -> GeoscienceScene:
    """Load a geoscience scene from .mat, .npz, .h5/.hdf5, .zarr, or GeoTIFF (.tif/.tiff)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")

    fmt = file_format.lower()
    if fmt == "auto":
        suf = p.suffix.lower()
        if suf == ".npz":
            fmt = "npz"
        elif suf in (".h5", ".hdf5"):
            fmt = "hdf5"
        elif suf == ".zarr" or (p.is_dir() and (p / ".zgroup").exists()):
            fmt = "zarr"
        elif suf in (".tif", ".tiff"):
            fmt = "geotiff"
        else:
            fmt = "mat"

    if fmt in ("npz", "numpy"):
        with np.load(p, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        return _dict_to_scene(data, source=str(p))

    if fmt == "mat":
        try:
            raw = sio.loadmat(str(p))
            data = {k: v for k, v in raw.items() if not k.startswith("__")}
        except NotImplementedError:
            import h5py
            data = {}
            with h5py.File(p, "r") as f:
                for k in f.keys():
                    if not k.startswith("#"):
                        arr = np.array(f[k])
                        data[k] = arr.T if arr.ndim == 2 else arr
        return _dict_to_scene(data, source=str(p))

    if fmt in ("hdf5", "h5"):
        import h5py
        data = {}
        with h5py.File(p, "r") as f:
            def _walk(grp):
                for k, v in grp.items():
                    if isinstance(v, h5py.Dataset):
                        data[k] = np.array(v)
                    else:
                        _walk(v)
            _walk(f)
        return _dict_to_scene(data, source=str(p))

    if fmt == "zarr":
        import zarr
        root = zarr.open(str(p), mode="r")
        data = {}
        def _walk_z(grp):
            for k, v in grp.items():
                if hasattr(v, "shape"):
                    data[k] = np.array(v)
                else:
                    _walk_z(v)
        _walk_z(root)
        return _dict_to_scene(data, source=str(p))

    if fmt == "geotiff":
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError("GeoTIFF loading requires rasterio (pip install rasterio or use environment.yml)") from exc
        with rasterio.open(p) as src:
            arr = src.read().astype(np.float32)
            nodata = src.nodata
            valid = np.all(np.isfinite(arr), axis=0)
            if nodata is not None:
                valid &= ~np.any(np.isclose(arr, nodata), axis=0)
            t = src.transform
            affine6 = (float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f))
            crs_str = src.crs.to_string() if src.crs else None
            names = [src.descriptions[i] or f"band_{i+1}" for i in range(src.count)]
        return GeoscienceScene(
            layers=arr,
            valid_mask=valid,
            layer_names=names,
            crs=crs_str,
            transform=affine6,
            metadata={"source": str(p)},
        )

    raise ValueError(f"Unsupported format: {file_format}")


def save_scene_npz(scene: GeoscienceScene, output_path: Union[str, Path]) -> Path:
    """Save a GeoscienceScene cleanly as a compressed .npz archive."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "layers": scene.layers.astype(np.float32),
        "valid_mask": scene.valid_mask.astype(np.uint8),
    }
    if scene.label_mask is not None:
        payload["label_mask"] = scene.label_mask.astype(np.float32)
    if scene.orientation_rad is not None:
        payload["orientation_rad"] = scene.orientation_rad.astype(np.float32)
    if scene.train_mask is not None:
        payload["train_mask"] = scene.train_mask.astype(np.uint8)
    if scene.test_mask is not None:
        payload["test_mask"] = scene.test_mask.astype(np.uint8)
    np.savez_compressed(out, **payload)
    return out


def generate_synthetic_geophysical_scene(
    height: int = 384,
    width: int = 384,
    n_faults: int = 12,
    seed: int = 42,
    add_nodata_border: bool = True,
) -> GeoscienceScene:
    """
    Generate a realistic multi-layer synthetic exploration geophysics scene:
      - Band 0: Total Magnetic Intensity (TMI) with regional gradient + magnetic dykes & fault offsets
      - Band 1: Bouguer Gravity with crustal basement blocks separated by faults
      - Band 2: Digital Elevation Model (DEM) with incised linear fault valleys & ridges
      - Band 3: Radiometric K/Th ratio correlated with altered fault corridors

    Includes exact 1-3px ground-truth fault mask + continuous strike orientation (radians in [0, pi))
    spanning N-S, E-W, NE-SW, and NW-SE trends so every azimuth is rigorously tested.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Smooth regional geological background
    reg_mag = 0.02 * xx - 0.015 * yy + gaussian_filter(rng.normal(0, 15.0, (height, width)), sigma=18.0)
    reg_grav = -0.01 * xx + 0.02 * yy + gaussian_filter(rng.normal(0, 10.0, (height, width)), sigma=24.0)
    reg_dem = 120.0 + 0.05 * yy + gaussian_filter(rng.normal(0, 25.0, (height, width)), sigma=15.0)
    reg_rad = 1.5 + gaussian_filter(rng.normal(0, 0.4, (height, width)), sigma=12.0)

    mag = reg_mag.astype(np.float32)
    grav = reg_grav.astype(np.float32)
    dem = reg_dem.astype(np.float32)
    rad = reg_rad.astype(np.float32)

    label = np.zeros((height, width), dtype=np.float32)
    orientation = np.zeros((height, width), dtype=np.float32)

    # Guarantee diverse azimuth coverage (including exact E-W=0, N-S=pi/2, and diagonals)
    preset_angles = [0.0, np.pi / 2.0, np.pi / 4.0, 3.0 * np.pi / 4.0]

    for k in range(n_faults):
        theta = preset_angles[k] if k < len(preset_angles) else float(rng.uniform(0.0, np.pi))
        cx = float(rng.uniform(0.18 * width, 0.82 * width))
        cy = float(rng.uniform(0.18 * height, 0.82 * height))
        half_len = float(rng.uniform(0.16 * min(height, width), 0.36 * min(height, width)))
        curvature = float(rng.uniform(-0.0012, 0.0012)) if k >= 4 else 0.0

        # Project coordinates onto fault-local frame (u along strike, v perpendicular)
        dx_c = xx - cx
        dy_c = yy - cy
        u = dx_c * np.cos(theta) + dy_c * np.sin(theta)
        v = -dx_c * np.sin(theta) + dy_c * np.cos(theta) - curvature * (u ** 2)

        along_mask = np.abs(u) <= half_len
        taper = np.clip(1.0 - (np.abs(u) / max(half_len, 1.0)) ** 6, 0.0, 1.0)

        # Geophysical signatures of a crustal fault/dyke:
        # 1) Magnetic dipole/dyke anomaly + step offset across fault
        mag_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(4.5, 8.5))
        mag_sigma = float(rng.uniform(2.0, 4.0))
        mag += (mag_amp * np.exp(-0.5 * (v / mag_sigma) ** 2) * taper).astype(np.float32)

        # 2) Gravity density step across basement fault
        grav_step = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 5.5))
        grav += (grav_step * np.tanh(v / 4.0) * taper).astype(np.float32)

        # 3) Topographic incised fault valley (DEM)
        dem_depth = float(rng.uniform(3.0, 7.0))
        dem -= (dem_depth * np.exp(-0.5 * (v / 2.8) ** 2) * taper).astype(np.float32)

        # 4) Hydrothermal alteration halo in radiometrics
        rad_amp = float(rng.uniform(0.5, 1.2))
        rad += (rad_amp * np.exp(-0.5 * (v / 3.2) ** 2) * taper).astype(np.float32)

        # Ground-truth fault centerline (1.5 px half-width) + strike angle
        fault_px = along_mask & (np.abs(v) <= 1.5)
        label[fault_px] = 1.0
        # Local tangent angle accounts for gentle curvature
        local_theta = (theta + np.arctan(2.0 * curvature * u)) % np.pi
        orientation[fault_px] = local_theta[fault_px]

    # Add realistic sensor noise
    mag += rng.normal(0.0, 0.6, (height, width)).astype(np.float32)
    grav += rng.normal(0.0, 0.4, (height, width)).astype(np.float32)
    dem += rng.normal(0.0, 0.5, (height, width)).astype(np.float32)
    rad += rng.normal(0.0, 0.08, (height, width)).astype(np.float32)

    valid_mask = np.ones((height, width), dtype=bool)
    if add_nodata_border:
        b = 8
        valid_mask[:b, :] = False
        valid_mask[-b:, :] = False
        valid_mask[:, :b] = False
        valid_mask[:, -b:] = False
        # Inject realistic GeoTIFF NoData sentinel in border to verify NoData safety
        for arr in (mag, grav, dem, rad):
            arr[~valid_mask] = -9999.0
        label[~valid_mask] = 0.0

    # Spatially disjoint default train/test split (left 75% train, 16px buffer, right 25% test)
    split_x = int(width * 0.72)
    buf = 16
    train_mask = valid_mask.copy()
    train_mask[:, split_x:] = False
    test_mask = valid_mask.copy()
    test_mask[:, : min(width, split_x + buf)] = False

    layers = np.stack([mag, grav, dem, rad], axis=0)
    return GeoscienceScene(
        layers=layers,
        valid_mask=valid_mask,
        label_mask=label,
        orientation_rad=orientation,
        train_mask=train_mask,
        test_mask=test_mask,
        layer_names=["TMI_mag", "Bouguer_grav", "DEM", "Rad_KTh"],
        metadata={"synthetic": True, "n_faults": n_faults, "seed": seed},
    )
