"""
Complete v3 Command-Line Interface for LineamentLearning (PyTorch-Native).

All subcommands are fully implemented (no stubs!):
  - train    : Train LineamentResUNet with geophysical derivatives, clDice & spatial block split
  - predict  : Hann-blended TTA inference -> probability map + skeleton + GeoJSON + PNG
  - evaluate : Buffer-tolerant Lineament P/R/F1 + Chamfer + Strike Rose-Diagram metrics
  - convert  : Convert legacy MATLAB .mat files to .npz / .h5 / .zarr (via mat_converter)
  - demo     : End-to-end synthetic multi-layer magnetics/gravity/DEM fault benchmark
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np

from .geophysics import build_geophysical_feature_stack
from .io_utils import (
    generate_synthetic_geophysical_scene,
    load_geoscience_scene,
    save_scene_npz,
)
from .engine import load_checkpoint, predict_full_scene, train_lineament_model
from .vectorize import export_lineaments_geojson, vectorize_probability_map
from .metrics import compute_buffer_lineament_metrics, compute_strike_rose_similarity


def _build_features_from_scene(scene, add_derivatives: bool = True):
    pot_idx = [0, 1] if (add_derivatives and scene.num_channels >= 2) else ([0] if add_derivatives else [])
    dem_idx = 2 if (add_derivatives and scene.num_channels >= 3) else None
    return build_geophysical_feature_stack(
        scene.layers,
        valid_mask=scene.valid_mask,
        layer_names=scene.layer_names,
        potential_field_indices=pot_idx,
        dem_index=dem_idx,
        include_valid_mask_channel=True,
    )


def _save_diagnostic_plot(
    raw_layer: np.ndarray,
    prob_map: np.ndarray,
    features,
    out_png: Path,
    gt_mask=None,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4.5))
    axes[0].imshow(raw_layer, cmap="RdBu_r")
    axes[0].set_title("Input Geophysics (Band 0)")
    axes[0].axis("off")

    idx = 1
    if gt_mask is not None:
        axes[idx].imshow(gt_mask, cmap="gray")
        axes[idx].set_title("Ground-Truth Faults")
        axes[idx].axis("off")
        idx += 1

    axes[idx].imshow(prob_map, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[idx].set_title("Predicted Probability")
    axes[idx].axis("off")

    axes[idx + 1].imshow(raw_layer, cmap="gray", alpha=0.65)
    for feat in features:
        axes[idx + 1].plot(feat.coords_rc[:, 1], feat.coords_rc[:, 0], color="cyan", linewidth=1.6)
    axes[idx + 1].set_title(f"Extracted Vectors (n={len(features)})")
    axes[idx + 1].axis("off")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cmd_train(args) -> int:
    scene = load_geoscience_scene(args.data, file_format=args.format)
    if scene.label_mask is None:
        raise ValueError("Training scene must contain 'label_mask' or legacy 'output' array.")
    feats, ch_names, joint_valid = _build_features_from_scene(scene, add_derivatives=not args.no_derivatives)
    res = train_lineament_model(
        features_chw=feats,
        label_hw=scene.label_mask,
        valid_mask_hw=joint_valid,
        output_dir=Path(args.output),
        channel_names=ch_names,
        orientation_hw=scene.orientation_rad,
        train_mask_hw=scene.train_mask,
        val_mask_hw=scene.test_mask,
        base_channels=args.base_channels,
        tile_size=args.tile_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_epoch=args.samples_per_epoch,
        lr=args.lr,
        seed=args.seed,
    )
    print(f"Training complete! Best val F1 (buf=3px): {res['best_val_f1_buf3']:.4f} | ckpt: {res['checkpoint_path']}")
    return 0


def cmd_predict(args) -> int:
    scene = load_geoscience_scene(args.data, file_format=args.format)
    feats, _, joint_valid = _build_features_from_scene(scene, add_derivatives=not args.no_derivatives)
    model, _ = load_checkpoint(Path(args.model))
    pred = predict_full_scene(
        model, feats, valid_mask_hw=joint_valid,
        tile_size=args.tile_size, overlap=args.overlap, tta_rotations=not args.no_tta,
    )
    skel, features = vectorize_probability_map(
        pred["prob_map"],
        low_thr=args.low_threshold,
        high_thr=args.high_threshold,
        min_length_px=args.min_length,
    )
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "probability_map.npy", pred["prob_map"])
    np.save(out_dir / "skeleton_mask.npy", skel.astype(np.uint8))
    if "orientation_rad" in pred:
        np.save(out_dir / "orientation_rad.npy", pred["orientation_rad"])
    gj = export_lineaments_geojson(features, out_dir / "lineaments.geojson", transform=scene.transform, crs=scene.crs)
    if args.visualize:
        _save_diagnostic_plot(feats[0], pred["prob_map"], features, out_dir / "prediction_overview.png", gt_mask=scene.label_mask)
    print(f"Prediction complete: {len(features)} vector lineaments saved to {gj}")
    return 0


def cmd_evaluate(args) -> int:
    scene = load_geoscience_scene(args.data, file_format=args.format)
    if scene.label_mask is None:
        raise ValueError("Evaluation scene requires ground-truth 'label_mask' or 'output'.")
    feats, _, joint_valid = _build_features_from_scene(scene, add_derivatives=not args.no_derivatives)
    model, _ = load_checkpoint(Path(args.model))
    pred = predict_full_scene(
        model, feats, valid_mask_hw=joint_valid,
        tile_size=args.tile_size, overlap=args.overlap, tta_rotations=not args.no_tta,
    )
    eval_mask = scene.test_mask if scene.test_mask is not None else joint_valid
    buf_metrics = compute_buffer_lineament_metrics(
        pred["prob_map"], scene.label_mask, eval_mask=eval_mask, threshold=args.threshold, buffer_px=args.buffer_px
    )
    _, pred_feats = vectorize_probability_map(pred["prob_map"] * eval_mask, low_thr=0.30, high_thr=args.threshold)
    _, gt_feats = vectorize_probability_map(scene.label_mask * eval_mask, low_thr=0.5, high_thr=0.5)
    rose_metrics = compute_strike_rose_similarity(pred_feats, gt_feats)
    summary = {**buf_metrics, **rose_metrics}
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_convert(args) -> int:
    # Delegate cleanly to existing mat_converter.py
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from mat_converter import MatConverter

    conv = MatConverter(verbose=True)
    if args.to == "numpy":
        conv.convert_to_numpy(args.input, args.output)
    elif args.to == "hdf5":
        conv.convert_to_hdf5(args.input, args.output)
    elif args.to == "zarr":
        conv.convert_to_zarr(args.input, args.output)
    return 0


def cmd_demo(args) -> int:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Generating realistic synthetic 4-layer exploration geophysics scene (TMI + Gravity + DEM + Rad)...")
    scene = generate_synthetic_geophysical_scene(height=args.size, width=args.size, n_faults=args.n_faults, seed=args.seed)
    save_scene_npz(scene, out_dir / "synthetic_scene.npz")

    feats, ch_names, joint_valid = _build_features_from_scene(scene, add_derivatives=True)
    print(f"Feature stack built: shape={feats.shape} ({len(ch_names)} channels: {', '.join(ch_names)})")

    train_res = train_lineament_model(
        features_chw=feats,
        label_hw=scene.label_mask,
        valid_mask_hw=joint_valid,
        output_dir=out_dir / "checkpoints",
        channel_names=ch_names,
        orientation_hw=scene.orientation_rad,
        train_mask_hw=scene.train_mask,
        val_mask_hw=scene.test_mask,
        base_channels=args.base_channels,
        tile_size=args.tile_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_epoch=args.samples_per_epoch,
        seed=args.seed,
    )
    model, _ = load_checkpoint(Path(train_res["checkpoint_path"]))
    pred = predict_full_scene(model, feats, valid_mask_hw=joint_valid, tile_size=args.tile_size, overlap=32, tta_rotations=True)
    skel, pred_feats = vectorize_probability_map(pred["prob_map"], low_thr=0.30, high_thr=0.50, min_length_px=10.0)
    _, gt_feats = vectorize_probability_map(scene.label_mask, low_thr=0.5, high_thr=0.5, min_length_px=10.0)

    val_m = compute_buffer_lineament_metrics(pred["prob_map"], scene.label_mask, eval_mask=scene.test_mask, threshold=0.5, buffer_px=3)
    rose_m = compute_strike_rose_similarity(pred_feats, gt_feats)
    export_lineaments_geojson(pred_feats, out_dir / "predicted_lineaments.geojson")
    _save_diagnostic_plot(feats[0], pred["prob_map"], pred_feats, out_dir / "demo_results.png", gt_mask=scene.label_mask)

    summary = {"best_val_f1_buf3": train_res["best_val_f1_buf3"], "test_metrics": val_m, "rose_metrics": rose_m}
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Demo complete!\n" + json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LineamentLearning v3 — PyTorch Dense Lineament Detection CLI")
    sub = p.add_subparsers(dest="command", required=True)

    # train
    tr = sub.add_parser("train", help="Train LineamentResUNet on .mat/.npz/.h5/.zarr/.tif")
    tr.add_argument("--data", required=True)
    tr.add_argument("--format", default="auto", choices=["auto", "mat", "npz", "numpy", "hdf5", "h5", "zarr", "geotiff"])
    tr.add_argument("--output", default="./runs/lineament_v3")
    tr.add_argument("--base-channels", type=int, default=32)
    tr.add_argument("--tile-size", type=int, default=128)
    tr.add_argument("--epochs", type=int, default=25)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--samples-per-epoch", type=int, default=200)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--no-derivatives", action="store_true")

    # predict
    pr = sub.add_parser("predict", help="Run Hann-blended TTA inference & GeoJSON vectorization")
    pr.add_argument("--model", required=True)
    pr.add_argument("--data", required=True)
    pr.add_argument("--format", default="auto")
    pr.add_argument("--output", required=True)
    pr.add_argument("--tile-size", type=int, default=128)
    pr.add_argument("--overlap", type=int, default=32)
    pr.add_argument("--low-threshold", type=float, default=0.30)
    pr.add_argument("--high-threshold", type=float, default=0.55)
    pr.add_argument("--min-length", type=float, default=10.0)
    pr.add_argument("--no-tta", action="store_true")
    pr.add_argument("--no-derivatives", action="store_true")
    pr.add_argument("--visualize", action="store_true")

    # evaluate
    ev = sub.add_parser("evaluate", help="Compute buffer-tolerant F1, Chamfer & Rose-Diagram metrics")
    ev.add_argument("--model", required=True)
    ev.add_argument("--data", required=True)
    ev.add_argument("--format", default="auto")
    ev.add_argument("--output", default="./evaluation_v3")
    ev.add_argument("--threshold", type=float, default=0.50)
    ev.add_argument("--buffer-px", type=int, default=3)
    ev.add_argument("--tile-size", type=int, default=128)
    ev.add_argument("--overlap", type=int, default=32)
    ev.add_argument("--no-tta", action="store_true")
    ev.add_argument("--no-derivatives", action="store_true")

    # convert
    cv = sub.add_parser("convert", help="Convert legacy MATLAB .mat to NumPy/HDF5/Zarr")
    cv.add_argument("--input", required=True)
    cv.add_argument("--output", required=True)
    cv.add_argument("--to", choices=["numpy", "hdf5", "zarr"], default="numpy")

    # demo
    dm = sub.add_parser("demo", help="Run end-to-end synthetic geophysical benchmark demo")
    dm.add_argument("--output", default="./runs/demo_v3")
    dm.add_argument("--size", type=int, default=256)
    dm.add_argument("--n-faults", type=int, default=10)
    dm.add_argument("--base-channels", type=int, default=16)
    dm.add_argument("--tile-size", type=int, default=96)
    dm.add_argument("--epochs", type=int, default=10)
    dm.add_argument("--batch-size", type=int, default=8)
    dm.add_argument("--samples-per-epoch", type=int, default=80)
    dm.add_argument("--seed", type=int, default=42)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "train": cmd_train,
        "predict": cmd_predict,
        "evaluate": cmd_evaluate,
        "convert": cmd_convert,
        "demo": cmd_demo,
    }
    return dispatch[args.command](args)


def main_train() -> int:
    return main(["train"] + sys.argv[1:])


def main_predict() -> int:
    return main(["predict"] + sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
