"""
Spatially Blocked Splitting & Joint Rotation-Aware PyTorch Dataset for LineamentLearning v3.

Fixes two major methodological defects in the legacy pipeline:
1. Spatial Leakage: enforces spatially disjoint block splits with an explicit buffer margin
   so overlapping tiles never leak between train and validation.
2. Physically Consistent Rotation/Flip Augmentation: rotates geophysical channels (bilinear),
   fault/valid masks (nearest), AND updates strike orientation angles theta -> (theta + d_theta) mod pi!
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import rotate as nd_rotate


def make_spatial_block_split(
    valid_mask: np.ndarray,
    val_fraction: float = 0.2,
    block_size: int = 128,
    buffer_px: int = 16,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Partition a 2D survey grid into spatially disjoint train and validation masks
    using checkerboard/random spatial blocks separated by an explicit guard buffer.
    Guarantees zero pixel or tile-edge overlap leakage between train and val.
    """
    H, W = valid_mask.shape
    valid = np.asarray(valid_mask, dtype=bool)
    n_rows = max(1, int(np.ceil(H / block_size)))
    n_cols = max(1, int(np.ceil(W / block_size)))

    blocks = []
    for r in range(n_rows):
        for c in range(n_cols):
            y0, y1 = r * block_size, min(H, (r + 1) * block_size)
            x0, x1 = c * block_size, min(W, (c + 1) * block_size)
            if np.any(valid[y0:y1, x0:x1]):
                blocks.append((r, c, y0, y1, x0, x1))

    if len(blocks) <= 1:
        # Fallback: vertical split with buffer
        split_x = int(W * (1.0 - val_fraction))
        train_m = valid.copy()
        train_m[:, split_x:] = False
        val_m = valid.copy()
        val_m[:, : min(W, split_x + buffer_px)] = False
        return train_m, val_m

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    n_val = max(1, int(round(len(blocks) * val_fraction)))
    val_indices = set(order[:n_val].tolist())

    raw_val = np.zeros((H, W), dtype=bool)
    raw_train = np.zeros((H, W), dtype=bool)
    for idx, (_, _, y0, y1, x0, x1) in enumerate(blocks):
        if idx in val_indices:
            raw_val[y0:y1, x0:x1] = True
        else:
            raw_train[y0:y1, x0:x1] = True

    # Enforce exact Euclidean buffer_px guard band around val blocks (even at corners)
    if buffer_px > 0:
        from scipy.ndimage import distance_transform_edt
        dist_to_val = distance_transform_edt(~raw_val)
        raw_train = raw_train & (dist_to_val >= float(buffer_px))

    return raw_train & valid, raw_val & valid


def augment_tile_jointly(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    valid_hw: np.ndarray,
    orient_hw: Optional[np.ndarray],
    rng: np.random.Generator,
    enable_arbitrary_rotation: bool = True,
    enable_flip: bool = True,
    noise_std: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Apply physically consistent geometric + geophysical augmentation to a tile:
      - Random 90-degree rotation (exact, zero interpolation blur)
      - Optional arbitrary rotation in [-45, +45] deg (bilinear for geophysics, nearest for masks)
      - Optional horizontal / vertical flips
      - Updates axial strike orientation theta in [0, pi) consistently under every transform!
    """
    img = image_chw.copy()
    lbl = label_hw.copy()
    val = valid_hw.copy()
    ori = orient_hw.copy() if orient_hw is not None else None

    # 1. Exact k*90 deg CCW rotation
    k = int(rng.integers(0, 4))
    if k > 0:
        img = np.rot90(img, k=k, axes=(1, 2)).copy()
        lbl = np.rot90(lbl, k=k).copy()
        val = np.rot90(val, k=k).copy()
        if ori is not None:
            # In image (row down, col right) coords, 90 deg CCW shifts angle by -pi/2 (mod pi)
            ori = np.rot90(ori, k=k).copy()
            ori = (ori - k * (np.pi / 2.0)) % np.pi

    # 2. Horizontal flip (x -> -x => theta -> (pi - theta) mod pi)
    if enable_flip and rng.random() < 0.5:
        img = img[:, :, ::-1].copy()
        lbl = lbl[:, ::-1].copy()
        val = val[:, ::-1].copy()
        if ori is not None:
            ori = (np.pi - ori[:, ::-1]) % np.pi

    # 3. Vertical flip (y -> -y => theta -> (pi - theta) mod pi)
    if enable_flip and rng.random() < 0.5:
        img = img[:, ::-1, :].copy()
        lbl = lbl[::-1, :].copy()
        val = val[::-1, :].copy()
        if ori is not None:
            ori = (np.pi - ori[::-1, :]) % np.pi

    # 4. Arbitrary fine rotation (improves continuous strike generalization)
    if enable_arbitrary_rotation and rng.random() < 0.5:
        angle_deg = float(rng.uniform(-45.0, 45.0))
        img = nd_rotate(img, angle=angle_deg, axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)
        lbl = (nd_rotate(lbl, angle=angle_deg, reshape=False, order=0, mode="constant", cval=0.0) > 0.5).astype(np.float32)
        val = (nd_rotate(val.astype(np.float32), angle=angle_deg, reshape=False, order=0, mode="constant", cval=0.0) > 0.5).astype(np.float32)
        if ori is not None:
            ori = nd_rotate(ori, angle=angle_deg, reshape=False, order=0, mode="constant", cval=0.0)
            ori = (ori - np.deg2rad(angle_deg)) % np.pi

    # 5. Mild geophysical amplitude jitter + sensor noise (skip final valid_mask channel if binary)
    if noise_std > 0:
        C = img.shape[0]
        # Only perturb continuous channels (all channels except trailing pure-binary valid_mask)
        n_cont = C - 1 if (C > 1 and np.all((img[-1] == 0.0) | (img[-1] == 1.0))) else C
        scale = rng.uniform(0.92, 1.08, size=(n_cont, 1, 1)).astype(np.float32)
        img[:n_cont] = img[:n_cont] * scale + rng.normal(0.0, noise_std, size=img[:n_cont].shape).astype(np.float32)
        img[:n_cont, val < 0.5] = 0.0

    return img, lbl, val, ori


class TiledLineamentDataset(Dataset):
    """
    Fault-balanced random-crop PyTorch Dataset over a 2D geophysical feature stack.

    Samples tile_size x tile_size windows strictly inside `region_mask`, ensuring
    `positive_sample_prob` fraction of crops center near a mapped fault so batches
    never starve on 1%-positive exploration grids.
    """

    def __init__(
        self,
        features_chw: np.ndarray,
        label_hw: np.ndarray,
        region_mask_hw: np.ndarray,
        orientation_hw: Optional[np.ndarray] = None,
        tile_size: int = 128,
        samples_per_epoch: int = 256,
        positive_sample_prob: float = 0.7,
        augment: bool = True,
        seed: int = 42,
    ):
        self.features = np.asarray(features_chw, dtype=np.float32)
        self.label = np.asarray(label_hw, dtype=np.float32)
        self.region_mask = np.asarray(region_mask_hw, dtype=bool)
        self.orientation = np.asarray(orientation_hw, dtype=np.float32) if orientation_hw is not None else None
        self.tile_size = int(tile_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.positive_sample_prob = float(positive_sample_prob)
        self.augment = augment
        self.seed = seed

        _, self.H, self.W = self.features.shape
        self.pos_coords = np.argwhere(self.region_mask & (self.label > 0.5))
        self.all_coords = np.argwhere(self.region_mask)
        if len(self.all_coords) == 0:
            raise ValueError("region_mask has zero valid pixels!")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _extract_padded_tile(self, arr: np.ndarray, cy: int, cx: int, is_3d: bool) -> np.ndarray:
        half = self.tile_size // 2
        y0, x0 = cy - half, cx - half
        y1, x1 = y0 + self.tile_size, x0 + self.tile_size

        sy0, sx0 = max(0, y0), max(0, x0)
        sy1, sx1 = min(self.H, y1), min(self.W, x1)
        dy0, dx0 = sy0 - y0, sx0 - x0
        dy1, dx1 = dy0 + (sy1 - sy0), dx0 + (sx1 - sx0)

        if is_3d:
            out = np.zeros((arr.shape[0], self.tile_size, self.tile_size), dtype=np.float32)
            out[:, dy0:dy1, dx0:dx1] = arr[:, sy0:sy1, sx0:sx1]
        else:
            out = np.zeros((self.tile_size, self.tile_size), dtype=np.float32)
            out[dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1]
        return out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 9973 + np.random.randint(0, 1_000_000) if self.augment else self.seed + idx)

        use_pos = (len(self.pos_coords) > 0) and (rng.random() < self.positive_sample_prob)
        if use_pos:
            cy, cx = self.pos_coords[int(rng.integers(0, len(self.pos_coords)))]
            # Jitter center so fault is not always dead-center of the tile
            jitter = self.tile_size // 4
            cy = int(np.clip(cy + rng.integers(-jitter, jitter + 1), 0, self.H - 1))
            cx = int(np.clip(cx + rng.integers(-jitter, jitter + 1), 0, self.W - 1))
        else:
            cy, cx = self.all_coords[int(rng.integers(0, len(self.all_coords)))]

        img = self._extract_padded_tile(self.features, int(cy), int(cx), is_3d=True)
        lbl = self._extract_padded_tile(self.label, int(cy), int(cx), is_3d=False)
        val = self._extract_padded_tile(self.region_mask.astype(np.float32), int(cy), int(cx), is_3d=False)
        ori = self._extract_padded_tile(self.orientation, int(cy), int(cx), is_3d=False) if self.orientation is not None else None

        if self.augment:
            img, lbl, val, ori = augment_tile_jointly(img, lbl, val, ori, rng=rng)

        sample: Dict[str, torch.Tensor] = {
            "image": torch.from_numpy(img.astype(np.float32)),
            "label": torch.from_numpy(lbl.astype(np.float32)).unsqueeze(0),
            "valid_mask": torch.from_numpy(val.astype(np.float32)).unsqueeze(0),
        }
        if ori is not None:
            sample["orientation"] = torch.from_numpy(ori.astype(np.float32)).unsqueeze(0)
        return sample
