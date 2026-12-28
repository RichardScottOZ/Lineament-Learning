"""
Comprehensive unit & integration test suite for LineamentLearning v3.

Covers:
1. Legacy bug fixes (DATASET.py np.int/bounds/cross-entropy, Utility.py NoData normalization,
   postprocessing.py eps=3.0 pixel clustering & rotation-invariant E-W lineament fitting)
2. Structural geophysics derivative filters & NoData safety
3. PyTorch LineamentResUNet (including odd 45x45 spatial shapes!), RotateNetTorch,
   SoftCLDice + Axial Orientation multi-task loss gradients
4. Spatially blocked train/val splitting (zero overlap leakage!) & joint rotation/orientation aug
5. Hann-blended TTA inference & checkpoint reload
6. Zhang-Suen skeletonization, N-S/E-W/diagonal polyline vectorization, GeoJSON CRS export,
   buffer-tolerant Lineament F1, and Strike Rose-Diagram similarity
7. Fast end-to-end synthetic geophysical train -> predict -> evaluate smoke test
"""

import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import Utility
import DATASET as legacy_dataset
from config import InferenceConfig
from postprocessing import PostProcessor
from lineament_learning import (
    LineamentResUNet,
    RotateNetTorch,
    LineamentMultiTaskLoss,
    build_geophysical_feature_stack,
    compute_buffer_lineament_metrics,
    compute_strike_rose_similarity,
    export_lineaments_geojson,
    first_vertical_derivative,
    generate_synthetic_geophysical_scene,
    load_checkpoint,
    load_geoscience_scene,
    make_spatial_block_split,
    multi_azimuth_hillshade,
    predict_full_scene,
    robust_normalize_layer,
    save_checkpoint,
    save_scene_npz,
    tilt_derivative,
    train_lineament_model,
    vectorize_probability_map,
    zhang_suen_skeletonize,
)
from lineament_learning.dataset import augment_tile_jointly


# ---------------------------------------------------------------------------
# 1. Legacy Bug-Fix Regression Tests
# ---------------------------------------------------------------------------

def test_legacy_myNormalizer_does_not_mutate_or_inject_100_spikes():
    raw = np.array([[10.0, 20.0, -32768.0], [30.0, 40.0, 50.0]], dtype=np.float32)
    raw_copy = raw.copy()
    norm = Utility.myNormalizer(raw)
    assert np.array_equal(raw, raw_copy), "myNormalizer mutated input in-place!"
    assert np.all(np.isfinite(norm))
    assert norm.min() >= 0.0 and norm.max() <= 1.0, "Sentinel spike leaked into normalized values!"
    assert norm[0, 2] == 0.0


def test_legacy_gaussian2DMatrix_and_cross_entropy_formula():
    g = legacy_dataset.gaussian2DMatrix(width=5, epsilon=0.9, type="gaussian")
    assert g.shape == (5, 5)
    assert np.isclose(g[2, 2], 1.0)

    # Verify evaluate() uses true cross-entropy y*log(yh), not yh*log(yh)
    ds = legacy_dataset.DATASET.__new__(legacy_dataset.DATASET)
    ds.x, ds.y = 10, 10
    ds.OUTPUT = np.zeros((10, 10), dtype=np.float32)
    ds.OUTPUT[5, :] = 1.0
    ds.MASK = np.ones((10, 10), dtype=np.float32)

    perfect = ds.OUTPUT.copy()
    wrong = 1.0 - ds.OUTPUT
    ce_perfect = ds.evaluate(perfect, expand=0, mask="all", etype="ce")[0]
    ce_wrong = ds.evaluate(wrong, expand=0, mask="all", etype="ce")[0]
    assert ce_perfect < 1e-4
    assert ce_wrong > 10.0, f"Cross-entropy did not penalize inverted predictions: {ce_wrong}"


def test_postprocessing_clusters_pixels_and_fits_horizontal_ew_lineament():
    cfg = InferenceConfig()
    assert cfg.eps >= 1.5, "Default DBSCAN eps must be >= 1.5 pixels!"
    proc = PostProcessor(cfg)

    # Create a purely horizontal East-West fault (row=30, col=10..90)
    pmap = np.zeros((64, 100), dtype=np.float32)
    pmap[29:32, 10:90] = 0.9

    cmap, lineaments = proc.extract_lineaments(pmap)
    assert len(lineaments) == 1, "DBSCAN failed to cluster horizontal lineament!"
    pts = lineaments[0]["points"]
    # Endpoints must span ~80 pixels along col (East-West) and stay near row=30
    col_span = float(pts[:, 1].max() - pts[:, 1].min())
    row_mean = float(pts[:, 0].mean())
    assert col_span > 70.0, f"Horizontal E-W lineament collapsed! col_span={col_span}"
    assert abs(row_mean - 30.0) < 1.5


# ---------------------------------------------------------------------------
# 2. Geophysics & I/O Tests
# ---------------------------------------------------------------------------

def test_geophysics_derivatives_and_nodata_safety(tmp_path):
    scene = generate_synthetic_geophysical_scene(height=128, width=128, n_faults=6, seed=7)
    feats, names, joint_valid = build_geophysical_feature_stack(
        scene.layers,
        valid_mask=scene.valid_mask,
        layer_names=scene.layer_names,
        potential_field_indices=[0, 1],
        dem_index=2,
        include_valid_mask_channel=True,
    )
    # 4 raw + 4*2 potential-field derivatives + 4 hillshades + 1 valid_mask = 17 channels
    assert feats.shape == (17, 128, 128)
    assert len(names) == 17
    assert np.all(np.isfinite(feats))
    # Border NoData pixels (-9999.0) must be cleanly zeroed out
    assert np.all(feats[:-1, ~joint_valid] == 0.0)

    # Tilt derivative bounded in [-pi/2, +pi/2]
    tdr = tilt_derivative(feats[0])
    assert tdr.min() >= -np.pi / 2 - 1e-4 and tdr.max() <= np.pi / 2 + 1e-4

    # Roundtrip NPZ save & load
    npz_path = save_scene_npz(scene, tmp_path / "scene.npz")
    reloaded = load_geoscience_scene(npz_path)
    assert reloaded.shape_hw == (128, 128)
    assert reloaded.num_channels == 4
    assert reloaded.label_mask is not None and reloaded.orientation_rad is not None


# ---------------------------------------------------------------------------
# 3. PyTorch Models, Losses & Augmentation Tests
# ---------------------------------------------------------------------------

def test_resunet_handles_odd_45x45_and_standard_tiles_with_multitask_loss():
    for sz in (45, 96, 128):
        model = LineamentResUNet(in_channels=10, base_channels=16, predict_orientation=True)
        x = torch.randn(2, 10, sz, sz)
        out = model(x)
        assert out["logits"].shape == (2, 1, sz, sz)
        assert out["orientation"].shape == (2, 2, sz, sz)
        # Orientation vectors are unit-normalized
        norms = torch.linalg.norm(out["orientation"], dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    # Multi-task Focal + Tversky + SoftCLDice + Axial Orientation backward pass
    loss_fn = LineamentMultiTaskLoss()
    y = torch.zeros(2, 1, 64, 64)
    y[:, :, 30:33, 10:54] = 1.0
    vm = torch.ones(2, 1, 64, 64)
    ori = torch.full((2, 1, 64, 64), float(np.pi / 4.0))

    model = LineamentResUNet(in_channels=6, base_channels=16, predict_orientation=True)
    x = torch.randn(2, 6, 64, 64, requires_grad=True)
    out = model(x)
    loss, parts = loss_fn(out, y, valid_mask=vm, target_orient_rad=ori)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert parts["cldice"] > 0 and parts["orient"] >= 0

    # Legacy RotateNetTorch baseline
    rnet = RotateNetTorch(in_channels=8, window_size=45)
    assert rnet(torch.randn(3, 8, 45, 45)).shape == (3, 1)


def test_spatial_block_split_zero_overlap_and_joint_orientation_augmentation():
    valid = np.ones((256, 256), dtype=bool)
    tr, va = make_spatial_block_split(valid, val_fraction=0.25, block_size=64, buffer_px=12, seed=42)
    assert np.any(tr) and np.any(va)
    # Zero overlap AND minimum distance between train and val >= buffer_px
    assert not np.any(tr & va)
    from scipy.ndimage import distance_transform_edt
    dist_va = distance_transform_edt(~va)
    assert dist_va[tr].min() >= 12.0

    # Joint augmentation preserves shapes and [0, pi) orientation range
    rng = np.random.default_rng(123)
    img = rng.normal(size=(5, 64, 64)).astype(np.float32)
    lbl = np.zeros((64, 64), dtype=np.float32)
    lbl[31:33, 10:54] = 1.0
    val = np.ones((64, 64), dtype=np.float32)
    ori = np.full((64, 64), 0.25, dtype=np.float32)
    i2, l2, v2, o2 = augment_tile_jointly(img, lbl, val, ori, rng=rng)
    assert i2.shape == img.shape and l2.shape == lbl.shape
    assert o2.min() >= 0.0 and o2.max() < np.pi + 1e-5


# ---------------------------------------------------------------------------
# 4. Vectorization, GeoJSON & Metrics Tests
# ---------------------------------------------------------------------------

def test_vectorization_all_azimuths_geojson_and_rose_metrics(tmp_path):
    pmap = np.zeros((160, 160), dtype=np.float32)
    # Horizontal E-W fault (strike ~ 90 deg)
    pmap[30:33, 20:130] = 0.9
    # Vertical N-S fault (strike ~ 0 deg)
    pmap[50:145, 40:43] = 0.9
    # Diagonal NE-SW fault (strike ~ 45 deg: row decreases as col increases)
    for k in range(70):
        r, c = 140 - k, 70 + k
        pmap[r - 1 : r + 2, c - 1 : c + 2] = 0.9

    skel, feats = vectorize_probability_map(pmap, low_thr=0.3, high_thr=0.5, min_length_px=20.0)
    assert skel.sum() > 100
    assert len(feats) >= 3
    strikes = sorted(f.strike_deg for f in feats)
    assert any(s < 10.0 or s > 170.0 for s in strikes), f"Missed N-S strike in {strikes}"
    assert any(80.0 < s < 100.0 for s in strikes), f"Missed E-W strike in {strikes}"
    assert any(35.0 < s < 55.0 for s in strikes), f"Missed NE-SW strike in {strikes}"

    # GeoJSON export with affine GeoTIFF transform
    affine = (50.0, 0.0, 500000.0, 0.0, -50.0, 6500000.0)
    gj_path = export_lineaments_geojson(feats, tmp_path / "faults.geojson", transform=affine, crs="EPSG:28354")
    gj = json.loads(gj_path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == len(feats)
    first_xy = gj["features"][0]["geometry"]["coordinates"][0]
    assert first_xy[0] > 500000.0 and first_xy[1] < 6500000.0

    # Buffer-tolerant F1: shifted by 2 pixels still scores 1.0 at buffer_px=3
    gt = np.zeros((100, 100), dtype=np.float32)
    gt[50, 10:90] = 1.0
    pred_shifted = np.zeros((100, 100), dtype=np.float32)
    pred_shifted[52, 10:90] = 0.9
    m = compute_buffer_lineament_metrics(pred_shifted, gt, threshold=0.5, buffer_px=3)
    assert m["f1"] == 1.0 and abs(m["chamfer_px"] - 2.0) < 0.1

    rose = compute_strike_rose_similarity(feats, feats)
    assert rose["rose_cosine_sim"] == 1.0


# ---------------------------------------------------------------------------
# 5. End-to-End Synthetic Geophysics Smoke Test (Train -> Reload -> TTA Predict)
# ---------------------------------------------------------------------------

def test_end_to_end_synthetic_train_and_tta_inference(tmp_path):
    scene = generate_synthetic_geophysical_scene(height=160, width=160, n_faults=8, seed=42)
    feats, ch_names, joint_valid = build_geophysical_feature_stack(
        scene.layers, valid_mask=scene.valid_mask, layer_names=scene.layer_names,
        potential_field_indices=[0, 1], dem_index=2, include_valid_mask_channel=True,
    )
    res = train_lineament_model(
        features_chw=feats,
        label_hw=scene.label_mask,
        valid_mask_hw=joint_valid,
        output_dir=tmp_path / "ckpt",
        channel_names=ch_names,
        orientation_hw=scene.orientation_rad,
        train_mask_hw=scene.train_mask,
        val_mask_hw=scene.test_mask,
        base_channels=12,
        tile_size=64,
        epochs=4,
        batch_size=4,
        samples_per_epoch=24,
        device=torch.device("cpu"),
    )
    ckpt_path = Path(res["checkpoint_path"])
    assert ckpt_path.is_file()

    model, meta = load_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert meta["channel_names"] == ch_names
    pred = predict_full_scene(model, feats, valid_mask_hw=joint_valid, tile_size=64, overlap=16, device=torch.device("cpu"), tta_rotations=True)
    assert pred["prob_map"].shape == (160, 160)
    assert pred["orientation_rad"].shape == (160, 160)
    assert pred["prob_map"].min() >= 0.0 and pred["prob_map"].max() <= 1.0
    assert np.all(pred["prob_map"][~joint_valid] == 0.0)
