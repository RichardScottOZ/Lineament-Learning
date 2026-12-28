"""
Structural Geophysics Normalization & Potential-Field / Topographic Derivative Filters.

Replaces the legacy -100.0 NoData sentinel hack with NoData-safe percentile/z-score
normalization and standard mineral-exploration structural filters:
- Horizontal Gradient Magnitude (THDR)
- First Vertical Derivative (1VD, FFT potential-field operator with mirror padding)
- Tilt Derivative (TDR = arctan(1VD / THDR), equalizes shallow & deep sources)
- Analytic Signal (AS = sqrt(gx^2 + gy^2 + gz^2))
- Multi-Azimuth DEM Hillshades (eliminates single-sun-angle bias)
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter


def robust_normalize_layer(
    layer: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    nodata_value: Optional[float] = None,
    clip_percentiles: Tuple[float, float] = (1.0, 99.0),
    method: str = "zscore",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    NoData-safe normalization of a single 2D geophysical grid.

    Never mutates the input array and never injects large sentinel spikes (-100.0);
    invalid/NoData pixels are cleanly set to 0.0 and tracked in `valid_mask`.

    Args:
        layer: 2D array (H, W)
        valid_mask: Optional boolean mask (H, W) of valid pixels
        nodata_value: Optional explicit NoData scalar (e.g. -9999.0 or -32768.0)
        clip_percentiles: Lower/upper percentiles for outlier winsorization
        method: 'zscore' (zero-mean, unit-std) or 'minmax' ([0, 1])

    Returns:
        (normalized_layer_float32, effective_valid_mask_bool)
    """
    arr = np.asarray(layer, dtype=np.float32)
    mask = np.isfinite(arr)
    if valid_mask is not None:
        mask = mask & np.asarray(valid_mask, dtype=bool)
    if nodata_value is not None and np.isfinite(nodata_value):
        mask = mask & ~np.isclose(arr, nodata_value, rtol=1e-5, atol=1e-5)

    out = np.zeros_like(arr, dtype=np.float32)
    if not np.any(mask):
        return out, mask

    vals = arr[mask].astype(np.float64)
    lo, hi = np.percentile(vals, clip_percentiles)
    if hi > lo:
        clipped = np.clip(vals, lo, hi)
    else:
        clipped = vals

    if method == "zscore":
        mean = float(clipped.mean())
        std = float(clipped.std())
        if std > 1e-8:
            out[mask] = ((clipped - mean) / std).astype(np.float32)
        else:
            out[mask] = 0.0
    elif method == "minmax":
        vmin = float(clipped.min())
        vmax = float(clipped.max())
        if vmax > vmin:
            out[mask] = ((clipped - vmin) / (vmax - vmin)).astype(np.float32)
        else:
            out[mask] = 0.0
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return out, mask


def robust_normalize_stack(
    layers_chw: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    nodata_value: Optional[float] = None,
    method: str = "zscore",
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize a (C, H, W) geophysical stack channel-by-channel with joint valid mask."""
    stack = np.asarray(layers_chw, dtype=np.float32)
    if stack.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got shape {stack.shape}")

    C, H, W = stack.shape
    out = np.zeros((C, H, W), dtype=np.float32)
    joint_mask = np.ones((H, W), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).copy()

    for c in range(C):
        norm_c, mask_c = robust_normalize_layer(
            stack[c], valid_mask=joint_mask, nodata_value=nodata_value, method=method
        )
        out[c] = norm_c
        joint_mask &= mask_c

    # Zero out any pixel invalid in any channel
    out[:, ~joint_mask] = 0.0
    return out, joint_mask


def horizontal_gradients(
    grid: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
    smooth_sigma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute horizontal derivatives (dg/dx, dg/dy) and Total Horizontal Derivative (THDR).
    THDR peaks directly over vertical lithological contacts and steep faults.
    """
    g = np.asarray(grid, dtype=np.float64)
    if smooth_sigma > 0:
        g = gaussian_filter(g, sigma=smooth_sigma, mode="nearest")
    gy, gx = np.gradient(g, dy, dx)
    thdr = np.hypot(gx, gy)
    return gx.astype(np.float32), gy.astype(np.float32), thdr.astype(np.float32)


def first_vertical_derivative(
    grid: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
    pad: int = 32,
    high_cut_sigma: float = 0.8,
) -> np.ndarray:
    """
    Compute the First Vertical Derivative (1VD = dG/dz) of a potential-field grid
    (magnetics or gravity) in the Fourier domain using mirror padding to suppress
    periodic edge ringing and mild Gaussian roll-off to damp high-frequency grid noise.
    """
    g = np.asarray(grid, dtype=np.float64)
    H, W = g.shape
    p = min(pad, max(4, min(H, W) // 2))
    g_pad = np.pad(g, ((p, p), (p, p)), mode="reflect")
    Hp, Wp = g_pad.shape

    ky = 2.0 * np.pi * np.fft.fftfreq(Hp, d=dy)
    kx = 2.0 * np.pi * np.fft.fftfreq(Wp, d=dx)
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)

    # Potential-field vertical derivative operator |k| with smooth Nyquist noise roll-off
    if high_cut_sigma > 0:
        k_nyq = np.pi / min(dx, dy)
        rolloff = np.exp(-0.5 * ((K / (k_nyq * high_cut_sigma)) ** 2))
    else:
        rolloff = 1.0

    G_fft = np.fft.fft2(g_pad)
    vd_pad = np.fft.ifft2(G_fft * K * rolloff).real
    return vd_pad[p : p + H, p : p + W].astype(np.float32)


def tilt_derivative(
    grid: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Tilt Derivative (Miller & Singh 1994):
        TDR = arctan(1VD / (THDR + eps)) in [-pi/2, +pi/2]
    Equalizes shallow and deep anomaly amplitudes; zero-crossings track fault/contact edges.
    """
    _, _, thdr = horizontal_gradients(grid, dx=dx, dy=dy)
    vd = first_vertical_derivative(grid, dx=dx, dy=dy)
    tdr = np.arctan2(vd, thdr + eps)
    return tdr.astype(np.float32)


def analytic_signal(
    grid: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
) -> np.ndarray:
    """
    3D Analytic Signal amplitude:
        AS = sqrt((dG/dx)^2 + (dG/dy)^2 + (dG/dz)^2)
    Peaks over magnetic source edges independent of magnetization inclination/declination.
    """
    gx, gy, _ = horizontal_gradients(grid, dx=dx, dy=dy)
    gz = first_vertical_derivative(grid, dx=dx, dy=dy)
    return np.sqrt(gx * gx + gy * gy + gz * gz).astype(np.float32)


def multi_azimuth_hillshade(
    dem: np.ndarray,
    azimuths_deg: Sequence[float] = (0.0, 45.0, 90.0, 135.0),
    altitude_deg: float = 35.0,
    dx: float = 1.0,
    dy: float = 1.0,
) -> np.ndarray:
    """
    Compute illumination-unbiased multi-azimuth hillshades (len(azimuths), H, W)
    from a Digital Elevation Model so topographic lineaments of all strikes are visible.
    """
    gx, gy, thdr = horizontal_gradients(dem, dx=dx, dy=dy)
    slope = np.arctan(thdr)
    aspect = np.arctan2(-gx, gy)
    alt_rad = np.deg2rad(altitude_deg)

    shades = []
    for az_deg in azimuths_deg:
        az_rad = np.deg2rad(az_deg)
        hs = (
            np.sin(alt_rad) * np.cos(slope)
            + np.cos(alt_rad) * np.sin(slope) * np.cos(az_rad - aspect)
        )
        shades.append(np.clip(hs, 0.0, 1.0).astype(np.float32))
    return np.stack(shades, axis=0)


def build_geophysical_feature_stack(
    raw_layers_chw: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    layer_names: Optional[Sequence[str]] = None,
    potential_field_indices: Optional[Sequence[int]] = None,
    dem_index: Optional[int] = None,
    include_valid_mask_channel: bool = True,
    dx: float = 1.0,
    dy: float = 1.0,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Construct a normalized multi-channel structural-geophysics feature stack:
      - Normalized raw input layers
      - For each potential-field layer (magnetics / gravity): THDR, 1VD, Tilt Derivative, Analytic Signal
      - For optional DEM layer: 4-azimuth hillshades (0, 45, 90, 135 deg)
      - Optional explicit valid-data mask channel (replaces legacy -100.0 NoData hack)

    Returns:
        (feature_stack_chw, channel_names, joint_valid_mask)
    """
    base_norm, joint_mask = robust_normalize_stack(raw_layers_chw, valid_mask=valid_mask, method="zscore")
    C, H, W = base_norm.shape
    names = list(layer_names) if layer_names is not None else [f"layer_{i+1}" for i in range(C)]

    channels: List[np.ndarray] = [base_norm[i] for i in range(C)]
    out_names: List[str] = list(names)

    for idx in (potential_field_indices or []):
        if 0 <= idx < C:
            g = base_norm[idx]
            _, _, thdr = horizontal_gradients(g, dx=dx, dy=dy)
            vd = first_vertical_derivative(g, dx=dx, dy=dy)
            tdr = tilt_derivative(g, dx=dx, dy=dy)
            asig = analytic_signal(g, dx=dx, dy=dy)
            for suffix, arr in [("thdr", thdr), ("1vd", vd), ("tdr", tdr), ("as", asig)]:
                arr_n, _ = robust_normalize_layer(arr, valid_mask=joint_mask, method="zscore")
                channels.append(arr_n)
                out_names.append(f"{names[idx]}_{suffix}")

    if dem_index is not None and 0 <= dem_index < C:
        shades = multi_azimuth_hillshade(base_norm[dem_index], dx=dx, dy=dy)
        for az, hs in zip((0, 45, 90, 135), shades):
            hs_n, _ = robust_normalize_layer(hs, valid_mask=joint_mask, method="zscore")
            channels.append(hs_n)
            out_names.append(f"{names[dem_index]}_hs{az}")

    if include_valid_mask_channel:
        channels.append(joint_mask.astype(np.float32))
        out_names.append("valid_mask")

    stack = np.stack(channels, axis=0).astype(np.float32)
    return stack, out_names, joint_mask
