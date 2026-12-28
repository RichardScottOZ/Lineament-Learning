"""
PyTorch Training & Hann-Blended Tiled Inference Engine for LineamentLearning v3.

Features:
- Native CUDA AMP FP16 (RTX 4090) & CPU fallback
- Self-contained checkpoints storing architecture hyperparams + channel names (never fails reload)
- Overlapping-tile Hann-window blended full-scene inference (eliminates tile seam artifacts)
- Optional 4-fold Dihedral Test-Time Augmentation (TTA) that cleanly de-rotates BOTH
  lineament probability maps AND axial strike-orientation fields (cos 2*theta, sin 2*theta)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader

from .models import LineamentResUNet
from .losses import LineamentMultiTaskLoss
from .dataset import TiledLineamentDataset, make_spatial_block_split


def _make_hann_window_2d(tile_size: int) -> np.ndarray:
    """2D cosine/Hann taper window with non-zero floor to avoid edge division artifacts."""
    w1d = np.hanning(tile_size).astype(np.float32)
    w1d = np.clip(w1d, 0.05, 1.0)
    return np.outer(w1d, w1d).astype(np.float32)


@torch.no_grad()
def predict_full_scene(
    model: LineamentResUNet,
    features_chw: np.ndarray,
    valid_mask_hw: Optional[np.ndarray] = None,
    tile_size: int = 128,
    overlap: int = 32,
    batch_size: int = 8,
    device: Optional[torch.device] = None,
    tta_rotations: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Run overlapping-tile Hann-blended dense inference across an arbitrary (C, H, W) grid.

    Returns:
        dict with:
          - 'prob_map': (H, W) float32 in [0, 1]
          - 'orientation_rad': (H, W) float32 strike angle in [0, pi) (if model predicts orientation)
          - 'orientation_coherence': (H, W) float32 in [0, 1] (vector length before atan2)
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    C, H, W = features_chw.shape
    ts = min(tile_size, max(32, max(H, W)))
    stride = max(16, ts - overlap)

    # Pad bottom/right if smaller than tile_size
    pad_h = max(0, ts - H)
    pad_w = max(0, ts - W)
    if pad_h > 0 or pad_w > 0:
        feat_pad = np.pad(features_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    else:
        feat_pad = features_chw
    Hp, Wp = feat_pad.shape[1], feat_pad.shape[2]

    ys = list(range(0, max(1, Hp - ts + 1), stride))
    if ys[-1] + ts < Hp:
        ys.append(Hp - ts)
    xs = list(range(0, max(1, Wp - ts + 1), stride))
    if xs[-1] + ts < Wp:
        xs.append(Wp - ts)

    coords = [(y, x) for y in ys for x in xs]
    win = _make_hann_window_2d(ts)

    prob_acc = np.zeros((Hp, Wp), dtype=np.float32)
    weight_acc = np.zeros((Hp, Wp), dtype=np.float32)
    cos_acc = np.zeros((Hp, Wp), dtype=np.float32) if model.predict_orientation else None
    sin_acc = np.zeros((Hp, Wp), dtype=np.float32) if model.predict_orientation else None

    rot_ks = (0, 1, 2, 3) if tta_rotations else (0,)

    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i : i + batch_size]
        tiles = np.stack([feat_pad[:, y : y + ts, x : x + ts] for y, x in batch_coords], axis=0)

        p_tile_sum = np.zeros((len(batch_coords), ts, ts), dtype=np.float32)
        c_tile_sum = np.zeros((len(batch_coords), ts, ts), dtype=np.float32) if model.predict_orientation else None
        s_tile_sum = np.zeros((len(batch_coords), ts, ts), dtype=np.float32) if model.predict_orientation else None

        for k in rot_ks:
            t_in = np.rot90(tiles, k=k, axes=(2, 3)).copy() if k > 0 else tiles
            x_t = torch.from_numpy(t_in).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(x_t)
            probs = torch.sigmoid(out["logits"].float()).squeeze(1).cpu().numpy()
            if k > 0:
                probs = np.rot90(probs, k=(4 - k) % 4, axes=(1, 2))
            p_tile_sum += probs

            if model.predict_orientation and "orientation" in out:
                ovec = out["orientation"].float().cpu().numpy()  # (B, 2, ts, ts)
                c2, s2 = ovec[:, 0], ovec[:, 1]
                if k > 0:
                    c2 = np.rot90(c2, k=(4 - k) % 4, axes=(1, 2))
                    s2 = np.rot90(s2, k=(4 - k) % 4, axes=(1, 2))
                    # De-rotate axial double-angle vector (2*theta -> 2*theta + k*pi => sign flip for odd k!)
                    if k % 2 == 1:
                        c2, s2 = -c2, -s2
                c_tile_sum += c2
                s_tile_sum += s2

        p_tile = p_tile_sum / len(rot_ks)
        for b_idx, (y, x) in enumerate(batch_coords):
            prob_acc[y : y + ts, x : x + ts] += p_tile[b_idx] * win
            weight_acc[y : y + ts, x : x + ts] += win
            if model.predict_orientation:
                cos_acc[y : y + ts, x : x + ts] += (c_tile_sum[b_idx] / len(rot_ks)) * win
                sin_acc[y : y + ts, x : x + ts] += (s_tile_sum[b_idx] / len(rot_ks)) * win

    prob_map = (prob_acc / np.maximum(weight_acc, 1e-6))[:H, :W]
    if valid_mask_hw is not None:
        prob_map[~np.asarray(valid_mask_hw, dtype=bool)] = 0.0

    result: Dict[str, np.ndarray] = {"prob_map": prob_map.astype(np.float32)}
    if model.predict_orientation:
        c_full = (cos_acc / np.maximum(weight_acc, 1e-6))[:H, :W]
        s_full = (sin_acc / np.maximum(weight_acc, 1e-6))[:H, :W]
        orient_rad = (0.5 * np.arctan2(s_full, c_full)) % np.pi
        coherence = np.clip(np.hypot(c_full, s_full), 0.0, 1.0)
        if valid_mask_hw is not None:
            m = np.asarray(valid_mask_hw, dtype=bool)
            orient_rad[~m] = 0.0
            coherence[~m] = 0.0
        result["orientation_rad"] = orient_rad.astype(np.float32)
        result["orientation_coherence"] = coherence.astype(np.float32)

    return result


def save_checkpoint(
    path: Path,
    model: LineamentResUNet,
    channel_names: List[str],
    metrics: Optional[Dict] = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_channels": model.in_channels,
            "base_channels": model.base_channels,
            "predict_orientation": model.predict_orientation,
            "channel_names": list(channel_names),
            "metrics": metrics or {},
        },
        path,
    )


def load_checkpoint(path: Path, device: Optional[torch.device] = None) -> Tuple[LineamentResUNet, Dict]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LineamentResUNet(
        in_channels=int(ckpt["in_channels"]),
        base_channels=int(ckpt.get("base_channels", 32)),
        predict_orientation=bool(ckpt.get("predict_orientation", True)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def train_lineament_model(
    features_chw: np.ndarray,
    label_hw: np.ndarray,
    valid_mask_hw: np.ndarray,
    output_dir: Path,
    channel_names: Optional[List[str]] = None,
    orientation_hw: Optional[np.ndarray] = None,
    train_mask_hw: Optional[np.ndarray] = None,
    val_mask_hw: Optional[np.ndarray] = None,
    base_channels: int = 32,
    tile_size: int = 128,
    epochs: int = 20,
    batch_size: int = 8,
    samples_per_epoch: int = 160,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict:
    """End-to-end PyTorch training loop with spatially blocked validation and AMP."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if train_mask_hw is None or val_mask_hw is None:
        train_mask_hw, val_mask_hw = make_spatial_block_split(
            valid_mask_hw, val_fraction=0.2, block_size=max(64, tile_size), buffer_px=16, seed=seed
        )

    predict_orient = orientation_hw is not None
    train_ds = TiledLineamentDataset(
        features_chw=features_chw,
        label_hw=label_hw,
        region_mask_hw=train_mask_hw,
        orientation_hw=orientation_hw,
        tile_size=tile_size,
        samples_per_epoch=samples_per_epoch,
        positive_sample_prob=0.75,
        augment=True,
        seed=seed,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    model = LineamentResUNet(
        in_channels=features_chw.shape[0],
        base_channels=base_channels,
        predict_orientation=predict_orient,
    ).to(device)
    criterion = LineamentMultiTaskLoss(w_orient=0.3 if predict_orient else 0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ch_names = channel_names or [f"ch_{i}" for i in range(features_chw.shape[0])]

    history: List[Dict] = []
    best_val_f1 = -1.0

    from .metrics import compute_buffer_lineament_metrics

    for epoch in range(1, epochs + 1):
        model.train()
        agg = {"total": 0.0, "focal": 0.0, "tversky": 0.0, "cldice": 0.0, "orient": 0.0}
        n_steps = 0
        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            vm = batch["valid_mask"].to(device)
            ori = batch["orientation"].to(device) if "orientation" in batch else None

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                outputs = model(x)
                loss, parts = criterion(outputs, y, valid_mask=vm, target_orient_rad=ori)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            for k in agg:
                agg[k] += parts[k]
            n_steps += 1
        scheduler.step()

        train_summary = {k: round(v / max(1, n_steps), 4) for k, v in agg.items()}

        # Validate on spatially disjoint validation mask using full tiled inference
        pred = predict_full_scene(
            model, features_chw, valid_mask_hw=valid_mask_hw,
            tile_size=tile_size, overlap=tile_size // 4, device=device, tta_rotations=False,
        )
        val_metrics = compute_buffer_lineament_metrics(
            pred_prob=pred["prob_map"],
            gt_mask=label_hw,
            eval_mask=val_mask_hw,
            threshold=0.5,
            buffer_px=3,
        )
        row = {"epoch": epoch, **train_summary, "val_f1_buf3": val_metrics["f1"], "val_prec_buf3": val_metrics["precision"], "val_rec_buf3": val_metrics["recall"]}
        history.append(row)

        if val_metrics["f1"] >= best_val_f1:
            best_val_f1 = val_metrics["f1"]
            save_checkpoint(output_dir / "best_model.pt", model, ch_names, metrics=val_metrics)

    save_checkpoint(output_dir / "final_model.pt", model, ch_names, metrics=history[-1] if history else {})
    return {
        "best_val_f1_buf3": best_val_f1,
        "history": history,
        "checkpoint_path": str(output_dir / "best_model.pt"),
    }
