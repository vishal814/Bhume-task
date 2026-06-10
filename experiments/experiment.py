#!/usr/bin/env python3
"""
experiment.py — Empirical comparison of 5 alignment methods on 6 truth plots.

Each method is tested INDEPENDENTLY on each truth plot.
For each method we search over a ±SEARCH_M metre grid to find the shift
that maximises its own signal, then measure:
  - IoU vs ground-truth polygon
  - Centroid error vs ground-truth centroid (metres)
  - Runtime (ms per plot)

Methods compared:
  0. No correction         (baseline floor — official position)
  1. Global median shift   (applies one shift computed from all 6 truths → leave-one-out)
  2. Boundary-raster grid  (brute-force overlap with boundaries.tif)
  3. Canny-edge grid       (brute-force overlap with Canny edges from imagery)
  4. NCC template match    (cv2.matchTemplate TM_CCOEFF_NORMED vs edges)
  5. Phase correlation     (FFT cross-power spectrum, boundary hint as reference)

Usage:
    uv run experiment.py
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds as rw_from_bounds
from shapely.affinity import translate
from shapely.ops import transform as shp_transform

# -- locate project root (works from both root and experiments/ subdir) -------
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if _HERE.name == "experiments" else _HERE
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)

from bhume import load
from bhume.geo import open_imagery, patch_for_plot

warnings.filterwarnings("ignore")

FIG_DIR = Path("experiments/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ────────────────────────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────────────────────────

VILLAGE_DIR = "data/Vadnerbhairav"   # village data directory
PAD_M       = 80.0         # padding around each plot patch (metres)
SEARCH_M    = 40.0         # ±metres to search for best shift
STEP_M      = 1.5          # grid step size (metres) — ~1 pixel at 1.19m/px

# ────────────────────────────────────────────────────────────────────
# HELPERS
# ────────────────────────────────────────────────────────────────────

def _utm_crs(lon: float) -> str:
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone}"


def _iou(a, b) -> float:
    """Intersection-over-union of two Shapely geometries."""
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0
    union = a.union(b).area
    return float(a.intersection(b).area / union) if union > 0 else 0.0


def _centroid_err_m(pred_utm, truth_utm) -> float:
    return float(pred_utm.centroid.distance(truth_utm.centroid))


def _rasterize_geom_merc(geom_4326, tf_fwd, bounds_merc, shape_hw):
    """
    Rasterize a lon/lat geometry into a binary mask (H, W) aligned to a merc patch.
    bounds_merc = (left, bottom, right, top) in EPSG:3857 metres.
    """
    H, W = shape_hw
    left, bottom, right, top = bounds_merc
    mask = np.zeros((H, W), dtype=np.uint8)

    polys = [geom_4326] if geom_4326.geom_type == "Polygon" else list(geom_4326.geoms)
    for poly in polys:
        coords = list(poly.exterior.coords)
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        xs_m, ys_m = tf_fwd.transform(xs, ys)
        pts = np.array([
            [(x - left) / (right - left) * W,
             (top - y) / (top - bottom) * H]
            for x, y in zip(xs_m, ys_m)
        ], dtype=np.float32).reshape(-1, 1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def _rasterize_outline_merc(geom_4326, tf_fwd, bounds_merc, shape_hw, thick=2):
    """Rasterize just the boundary outline (not filled)."""
    H, W = shape_hw
    left, bottom, right, top = bounds_merc
    mask = np.zeros((H, W), dtype=np.uint8)

    polys = [geom_4326] if geom_4326.geom_type == "Polygon" else list(geom_4326.geoms)
    for poly in polys:
        coords = list(poly.exterior.coords)
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        xs_m, ys_m = tf_fwd.transform(xs, ys)
        pts = np.array([
            [(x - left) / (right - left) * W,
             (top - y) / (top - bottom) * H]
            for x, y in zip(xs_m, ys_m)
        ], dtype=np.float32).reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(mask, [pts], isClosed=True, color=1, thickness=thick)
    return mask


def _apply_shift_merc_to_4326(geom_4326, dx_m, dy_m, utm, tf_fwd, tf_rev):
    """Shift a 4326 geometry by (dx_m, dy_m) in UTM metres, return 4326."""
    g_utm = shp_transform(lambda xs, ys, z=None: tf_fwd.transform(xs, ys), geom_4326)
    g_shifted = translate(g_utm, dx_m, dy_m)
    return shp_transform(lambda xs, ys, z=None: tf_rev.transform(xs, ys), g_shifted)


def _brute_force_search(score_fn, search_m, step_m, extra_info=""):
    """
    Grid search over (dx, dy) in ±search_m at step_m resolution.
    score_fn(dx_m, dy_m) -> scalar (higher = better)
    Returns (best_dx, best_dy, best_score, n_evals)
    """
    steps = np.arange(-search_m, search_m + step_m, step_m)
    best_score = -np.inf
    best_dx, best_dy = 0.0, 0.0
    n_evals = 0
    for dx in steps:
        for dy in steps:
            s = score_fn(float(dx), float(dy))
            n_evals += 1
            if s > best_score:
                best_score = s
                best_dx, best_dy = float(dx), float(dy)
    return best_dx, best_dy, best_score, n_evals


def _psr(corr, peak_loc, exclusion=5):
    py, px = peak_loc
    peak_val = float(corr[py, px])
    r0, r1 = max(0, py - exclusion), min(corr.shape[0], py + exclusion + 1)
    c0, c1 = max(0, px - exclusion), min(corr.shape[1], px + exclusion + 1)
    mask = np.ones_like(corr, dtype=bool)
    mask[r0:r1, c0:c1] = False
    sl = corr[mask]
    if sl.size < 5 or sl.std() < 1e-9:
        return 0.0
    return float((peak_val - sl.mean()) / sl.std())


# ────────────────────────────────────────────────────────────────────
# LOAD DATA
# ────────────────────────────────────────────────────────────────────

print("Loading village data...")
village = load(VILLAGE_DIR)
truths = village.example_truths
assert truths is not None, "No example_truths.geojson found"
truth_pns = list(truths.index)
print(f"  Plots: {len(village.plots)}, Truths: {len(truth_pns)} — {truth_pns}")

lon0 = village.plots.geometry.iloc[0].centroid.x
lat0 = village.plots.geometry.iloc[0].centroid.y
utm  = _utm_crs(lon0)
lat_rad = np.radians(abs(lat0))
merc_scale = np.cos(lat_rad)   # ~0.937 at lat 20°N

# CRS transforms
with open_imagery(village.imagery_path) as _src:
    merc_crs = str(_src.crs)
tf_4326_to_merc = Transformer.from_crs("EPSG:4326", merc_crs, always_xy=True)
tf_merc_to_4326 = Transformer.from_crs(merc_crs, "EPSG:4326", always_xy=True)
tf_4326_to_utm  = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
tf_utm_to_4326  = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)

plots_utm  = village.plots.to_crs(utm)
truths_utm = truths.to_crs(utm)

# ────────────────────────────────────────────────────────────────────
# METHOD 0 — No correction (official position)
# ────────────────────────────────────────────────────────────────────

print("\n=== Method 0: No correction (official) ===")
m0_results = {}
for pn in truth_pns:
    off_utm = plots_utm.loc[pn, "geometry"]
    tru_utm = truths_utm.loc[pn, "geometry"]
    m0_results[pn] = {
        "iou":  _iou(off_utm, tru_utm),
        "cerr": _centroid_err_m(off_utm, tru_utm),
        "dx_m": 0.0,
        "dy_m": 0.0,
        "time_ms": 0.0,
    }
    print(f"  {pn}: IoU={m0_results[pn]['iou']:.3f}  centroid_err={m0_results[pn]['cerr']:.1f}m")

# ────────────────────────────────────────────────────────────────────
# METHOD 1 — Global median shift (leave-one-out)
# ────────────────────────────────────────────────────────────────────

print("\n=== Method 1: Global median shift (leave-one-out) ===")
m1_results = {}
for pn in truth_pns:
    t0 = time.perf_counter()
    # Compute shift from OTHER truths (leave-one-out — avoids overfitting)
    other_pns = [p for p in truth_pns if p != pn]
    dxs, dys = [], []
    for op in other_pns:
        o = plots_utm.loc[op, "geometry"].centroid
        t = truths_utm.loc[op, "geometry"].centroid
        dxs.append(t.x - o.x)
        dys.append(t.y - o.y)
    mdx = float(np.median(dxs))
    mdy = float(np.median(dys))
    dt = (time.perf_counter() - t0) * 1000

    off_utm = plots_utm.loc[pn, "geometry"]
    tru_utm = truths_utm.loc[pn, "geometry"]
    pred_utm = translate(off_utm, mdx, mdy)
    m1_results[pn] = {
        "iou":  _iou(pred_utm, tru_utm),
        "cerr": _centroid_err_m(pred_utm, tru_utm),
        "dx_m": mdx,
        "dy_m": mdy,
        "time_ms": dt,
    }
    print(f"  {pn}: IoU={m1_results[pn]['iou']:.3f}  centroid_err={m1_results[pn]['cerr']:.1f}m "
          f"  shift=({mdx:.1f},{mdy:.1f})m  t={dt:.1f}ms")

# ────────────────────────────────────────────────────────────────────
# METHOD 2 — Boundary-raster brute-force grid search
# ────────────────────────────────────────────────────────────────────

print(f"\n=== Method 2: Boundary-raster grid search (±{SEARCH_M}m @ {STEP_M}m) ===")
m2_results = {}

with open_imagery(village.imagery_path) as img_src, \
     rasterio.open(village.boundaries_path) as bnd_src:

    for pn in truth_pns:
        t0 = time.perf_counter()
        off_geom  = village.plots.loc[pn, "geometry"]
        tru_utm   = truths_utm.loc[pn, "geometry"]

        # Extract imagery patch to get bounds/shape reference
        patch = patch_for_plot(img_src, off_geom, pad_m=PAD_M)
        H, W  = patch.image.shape[:2]
        bounds = patch.bounds   # (left, bottom, right, top) merc

        # Rasterize official boundary (filled) into patch space
        ref_mask = _rasterize_geom_merc(off_geom, tf_4326_to_merc, bounds, (H, W))

        # Read boundary hint at same resolution
        left, bottom, right, top = bounds
        bnd_win   = rw_from_bounds(left, bottom, right, top, transform=bnd_src.transform)
        bnd_patch = bnd_src.read(1, window=bnd_win, out_shape=(H, W),
                                 resampling=rasterio.enums.Resampling.nearest)
        hint_bin  = (bnd_patch > 127).astype(np.uint8)

        has_signal = hint_bin.sum() > 5
        px_w  = (right - left) / W   # metres per pixel (x)
        px_h  = (top - bottom) / H   # metres per pixel (y)

        if not has_signal:
            # Fall back: record NaN
            best_dx_m, best_dy_m = 0.0, 0.0
            best_score = 0.0
        else:
            # Score = overlap of shifted boundary mask with hint
            def score_bnd(dx_m, dy_m):
                dc = dx_m / px_w
                dr = -dy_m / px_h    # row = positive downward
                M  = np.float32([[1, 0, dc], [0, 1, dr]])
                shifted = cv2.warpAffine(ref_mask.astype(np.float32), M, (W, H))
                return float(np.logical_and(shifted > 0.5, hint_bin > 0).sum())

            best_dx_m, best_dy_m, best_score, _ = _brute_force_search(
                score_bnd, SEARCH_M, STEP_M
            )

        # Convert shift (in imagery/merc) to UTM metres
        # merc x ≈ UTM x;  merc y needs scale correction
        dx_utm = best_dx_m
        dy_utm = best_dy_m * merc_scale

        off_utm  = plots_utm.loc[pn, "geometry"]
        pred_utm = translate(off_utm, dx_utm, dy_utm)
        dt = (time.perf_counter() - t0) * 1000

        m2_results[pn] = {
            "iou":       _iou(pred_utm, tru_utm),
            "cerr":      _centroid_err_m(pred_utm, tru_utm),
            "dx_m":      dx_utm,
            "dy_m":      dy_utm,
            "score":     best_score,
            "has_signal": has_signal,
            "time_ms":   dt,
        }
        print(f"  {pn}: IoU={m2_results[pn]['iou']:.3f}  centroid_err={m2_results[pn]['cerr']:.1f}m "
              f"  shift=({dx_utm:.1f},{dy_utm:.1f})m  overlap={best_score:.0f}px  "
              f"signal={'yes' if has_signal else 'NO'}  t={dt:.0f}ms")

# ────────────────────────────────────────────────────────────────────
# METHOD 3 — Canny-edge brute-force grid search
# ────────────────────────────────────────────────────────────────────

print(f"\n=== Method 3: Canny-edge grid search (±{SEARCH_M}m @ {STEP_M}m) ===")
m3_results = {}

# Try multiple Canny thresholds and pick the one with most edges
CANNY_PAIRS = [(15, 40), (20, 60), (30, 80), (50, 120)]

with open_imagery(village.imagery_path) as img_src:
    for pn in truth_pns:
        t0 = time.perf_counter()
        off_geom = village.plots.loc[pn, "geometry"]
        tru_utm  = truths_utm.loc[pn, "geometry"]

        patch  = patch_for_plot(img_src, off_geom, pad_m=PAD_M)
        H, W   = patch.image.shape[:2]
        bounds = patch.bounds
        left, bottom, right, top = bounds

        ref_mask = _rasterize_geom_merc(off_geom, tf_4326_to_merc, bounds, (H, W))
        ref_outline = _rasterize_outline_merc(off_geom, tf_4326_to_merc, bounds, (H, W), thick=2)

        # Auto-select Canny thresholds: pick thresholds that give ~2-8% edge density
        gray = cv2.cvtColor(patch.image, cv2.COLOR_RGB2GRAY)
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)

        best_edges = None
        best_edge_density = 0.0
        for lo, hi in CANNY_PAIRS:
            e = cv2.Canny(gray_eq, lo, hi)
            density = e.sum() / 255 / e.size
            if 0.01 < density < 0.12:
                if best_edges is None or abs(density - 0.05) < abs(best_edge_density - 0.05):
                    best_edges = e
                    best_edge_density = density
        if best_edges is None:
            best_edges = cv2.Canny(gray_eq, 20, 60)

        px_w = (right - left) / W
        px_h = (top - bottom) / H

        edge_sum = best_edges.astype(np.float32) / 255.0

        # Score = sum of edge values under the shifted boundary outline
        def score_canny(dx_m, dy_m):
            dc = dx_m / px_w
            dr = -dy_m / px_h
            M  = np.float32([[1, 0, dc], [0, 1, dr]])
            shifted_outline = cv2.warpAffine(ref_outline.astype(np.float32), M, (W, H))
            return float((shifted_outline > 0.5) * edge_sum).sum() if True else 0.0

        # Faster vectorised version
        def score_canny_v2(dx_m, dy_m):
            dc = dx_m / px_w
            dr = -dy_m / px_h
            M  = np.float32([[1, 0, dc], [0, 1, dr]])
            shifted_outline = cv2.warpAffine(ref_outline.astype(np.float32), M, (W, H))
            return float(np.sum((shifted_outline > 0.5) & (edge_sum > 0)))

        best_dx_m, best_dy_m, best_score, n_evals = _brute_force_search(
            score_canny_v2, SEARCH_M, STEP_M
        )

        dx_utm = best_dx_m
        dy_utm = best_dy_m * merc_scale

        off_utm  = plots_utm.loc[pn, "geometry"]
        pred_utm = translate(off_utm, dx_utm, dy_utm)
        dt = (time.perf_counter() - t0) * 1000

        m3_results[pn] = {
            "iou":       _iou(pred_utm, tru_utm),
            "cerr":      _centroid_err_m(pred_utm, tru_utm),
            "dx_m":      dx_utm,
            "dy_m":      dy_utm,
            "score":     best_score,
            "edge_density": best_edge_density,
            "time_ms":   dt,
        }
        print(f"  {pn}: IoU={m3_results[pn]['iou']:.3f}  centroid_err={m3_results[pn]['cerr']:.1f}m "
              f"  shift=({dx_utm:.1f},{dy_utm:.1f})m  edge_score={best_score:.0f}  "
              f"edge_density={best_edge_density:.3f}  t={dt:.0f}ms")

# ────────────────────────────────────────────────────────────────────
# METHOD 4 — NCC template matching (cv2.matchTemplate)
# ────────────────────────────────────────────────────────────────────

print(f"\n=== Method 4: NCC template matching (TM_CCOEFF_NORMED vs Canny edges) ===")
m4_results = {}

with open_imagery(village.imagery_path) as img_src:
    for pn in truth_pns:
        t0 = time.perf_counter()
        off_geom = village.plots.loc[pn, "geometry"]
        tru_utm  = truths_utm.loc[pn, "geometry"]

        patch  = patch_for_plot(img_src, off_geom, pad_m=PAD_M)
        H, W   = patch.image.shape[:2]
        bounds = patch.bounds
        left, bottom, right, top = bounds

        ref_outline = _rasterize_outline_merc(off_geom, tf_4326_to_merc, bounds, (H, W), thick=2)

        gray = cv2.cvtColor(patch.image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
        edges = cv2.Canny(gray_eq, 20, 60).astype(np.float32)

        px_w = (right - left) / W
        px_h = (top - bottom) / H

        # Template = the rasterized boundary outline
        # Search image = edge map, padded by SEARCH_M/px_w pixels
        search_px = int(SEARCH_M / min(px_w, px_h)) + 5

        # Pad the edge image
        padded = cv2.copyMakeBorder(edges, search_px, search_px, search_px, search_px,
                                    cv2.BORDER_CONSTANT, value=0)
        template = ref_outline.astype(np.float32)

        best_dx_m, best_dy_m, ncc_peak = 0.0, 0.0, -1.0
        if template.shape[0] < padded.shape[0] and template.shape[1] < padded.shape[1]:
            try:
                result = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)
                _, ncc_peak, _, max_loc = cv2.minMaxLoc(result)
                ncc_peak = float(ncc_peak)
                # max_loc = (col, row) in result → shift relative to unpadded image
                dc = max_loc[0] - search_px   # positive = moved right
                dr = max_loc[1] - search_px   # positive = moved down

                # Filter: only accept if shift within ±SEARCH_M
                if abs(dc * px_w) <= SEARCH_M and abs(dr * px_h) <= SEARCH_M:
                    best_dx_m = dc * px_w
                    best_dy_m = -dr * px_h   # flip: row↓ = south

                    # Also compare against boundary-raster NCC
                    # (separate check)
            except cv2.error as e:
                print(f"    NCC error for {pn}: {e}")

        dx_utm = best_dx_m
        dy_utm = best_dy_m * merc_scale

        off_utm  = plots_utm.loc[pn, "geometry"]
        pred_utm = translate(off_utm, dx_utm, dy_utm)
        dt = (time.perf_counter() - t0) * 1000

        m4_results[pn] = {
            "iou":      _iou(pred_utm, tru_utm),
            "cerr":     _centroid_err_m(pred_utm, tru_utm),
            "dx_m":     dx_utm,
            "dy_m":     dy_utm,
            "ncc_peak": ncc_peak,
            "time_ms":  dt,
        }
        print(f"  {pn}: IoU={m4_results[pn]['iou']:.3f}  centroid_err={m4_results[pn]['cerr']:.1f}m "
              f"  shift=({dx_utm:.1f},{dy_utm:.1f})m  NCC_peak={ncc_peak:.3f}  t={dt:.0f}ms")

# ────────────────────────────────────────────────────────────────────
# METHOD 5 — Phase correlation (FFT-based)
# Test 5a: boundary hint vs rasterized mask
# Test 5b: Canny edges vs rasterized mask (no boundary hint)
# ────────────────────────────────────────────────────────────────────

print(f"\n=== Method 5: Phase correlation ===")
m5a_results = {}  # boundary hint
m5b_results = {}  # Canny edges

with open_imagery(village.imagery_path) as img_src, \
     rasterio.open(village.boundaries_path) as bnd_src:

    for pn in truth_pns:
        t0 = time.perf_counter()
        off_geom = village.plots.loc[pn, "geometry"]
        tru_utm  = truths_utm.loc[pn, "geometry"]

        patch  = patch_for_plot(img_src, off_geom, pad_m=PAD_M)
        H, W   = patch.image.shape[:2]
        bounds = patch.bounds
        left, bottom, right, top = bounds

        ref_mask = _rasterize_geom_merc(off_geom, tf_4326_to_merc, bounds, (H, W))

        left, bottom, right, top = bounds
        bnd_win   = rw_from_bounds(left, bottom, right, top, transform=bnd_src.transform)
        bnd_patch = bnd_src.read(1, window=bnd_win, out_shape=(H, W),
                                 resampling=rasterio.enums.Resampling.nearest)
        hint_bin  = (bnd_patch > 127).astype(np.float32)

        gray = cv2.cvtColor(patch.image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
        edges = cv2.Canny(gray_eq, 20, 60).astype(np.float32) / 255.0

        px_w = (right - left) / W
        px_h = (top - bottom) / H
        search_px = int(SEARCH_M / min(px_w, px_h)) + 2

        def phase_corr_shift(reference, target, max_px):
            """
            Find (dc, dr) = shift of target relative to reference using phase correlation.
            Returns (dc, dr, psr_score).
            """
            if target.sum() < 3:
                return 0.0, 0.0, 0.0
            F1 = np.fft.fft2(reference.astype(np.float32))
            F2 = np.fft.fft2(target.astype(np.float32))
            R  = F1 * np.conj(F2)
            denom = np.abs(R) + 1e-8
            corr  = np.real(np.fft.ifft2(R / denom))
            corr_s = np.fft.fftshift(corr)
            cy, cx = H // 2, W // 2
            r0 = max(0, cy - max_px); r1 = min(H, cy + max_px + 1)
            c0 = max(0, cx - max_px); c1 = min(W, cx + max_px + 1)
            roi   = corr_s[r0:r1, c0:c1]
            if roi.size == 0:
                return 0.0, 0.0, 0.0
            peak  = np.unravel_index(roi.argmax(), roi.shape)
            psr   = _psr(roi, peak)
            psr_n = min(1.0, max(0.0, psr / 20.0))
            dr = peak[0] + r0 - cy
            dc = peak[1] + c0 - cx
            return float(dc), float(dr), psr_n

        # 5a: boundary hint
        dc_a, dr_a, psr_a = phase_corr_shift(ref_mask, hint_bin, search_px)
        dx_merc_a = dc_a * px_w
        dy_merc_a = -dr_a * px_h
        dx_utm_a  = dx_merc_a
        dy_utm_a  = dy_merc_a * merc_scale

        off_utm  = plots_utm.loc[pn, "geometry"]
        pred_utm_a = translate(off_utm, dx_utm_a, dy_utm_a)

        # 5b: Canny edges
        dc_b, dr_b, psr_b = phase_corr_shift(ref_mask, edges, search_px)
        dx_merc_b = dc_b * px_w
        dy_merc_b = -dr_b * px_h
        dx_utm_b  = dx_merc_b
        dy_utm_b  = dy_merc_b * merc_scale
        pred_utm_b = translate(off_utm, dx_utm_b, dy_utm_b)

        dt = (time.perf_counter() - t0) * 1000

        m5a_results[pn] = {
            "iou":  _iou(pred_utm_a, tru_utm),
            "cerr": _centroid_err_m(pred_utm_a, tru_utm),
            "dx_m": dx_utm_a, "dy_m": dy_utm_a,
            "psr":  psr_a, "has_signal": hint_bin.sum() > 5,
            "time_ms": dt / 2,
        }
        m5b_results[pn] = {
            "iou":  _iou(pred_utm_b, tru_utm),
            "cerr": _centroid_err_m(pred_utm_b, tru_utm),
            "dx_m": dx_utm_b, "dy_m": dy_utm_b,
            "psr":  psr_b,
            "time_ms": dt / 2,
        }

        print(f"  {pn}:")
        print(f"    5a [bnd hint] : IoU={m5a_results[pn]['iou']:.3f}  "
              f"cerr={m5a_results[pn]['cerr']:.1f}m  "
              f"shift=({dx_utm_a:.1f},{dy_utm_a:.1f})m  PSR={psr_a:.2f}  "
              f"signal={'yes' if hint_bin.sum() > 5 else 'NO'}")
        print(f"    5b [canny]    : IoU={m5b_results[pn]['iou']:.3f}  "
              f"cerr={m5b_results[pn]['cerr']:.1f}m  "
              f"shift=({dx_utm_b:.1f},{dy_utm_b:.1f})m  PSR={psr_b:.2f}")

# ────────────────────────────────────────────────────────────────────
# ALSO: Oracle (best possible given per-plot truth)
# ────────────────────────────────────────────────────────────────────

print(f"\n=== Oracle: Best possible IoU (brute-force vs truth) ===")
oracle_results = {}
with open_imagery(village.imagery_path) as img_src:
    for pn in truth_pns:
        t0 = time.perf_counter()
        off_utm = plots_utm.loc[pn, "geometry"]
        tru_utm = truths_utm.loc[pn, "geometry"]
        # True shift (from actual truth centroid)
        true_dx = tru_utm.centroid.x - off_utm.centroid.x
        true_dy = tru_utm.centroid.y - off_utm.centroid.y
        pred_at_truth = translate(off_utm, true_dx, true_dy)
        dt = (time.perf_counter() - t0) * 1000
        oracle_results[pn] = {
            "iou":  _iou(pred_at_truth, tru_utm),
            "cerr": _centroid_err_m(pred_at_truth, tru_utm),
            "dx_m": true_dx, "dy_m": true_dy,
            "time_ms": dt * 1000,
        }
        print(f"  {pn}: IoU={oracle_results[pn]['iou']:.3f}  "
              f"shift=({true_dx:.1f},{true_dy:.1f})m  cerr=0.0m")

# ────────────────────────────────────────────────────────────────────
# SUMMARY TABLE
# ────────────────────────────────────────────────────────────────────

methods = {
    "M0 Official (no shift)":    m0_results,
    "M1 Global median (LOO)":    m1_results,
    "M2 Bnd-raster grid":        m2_results,
    "M3 Canny-edge grid":        m3_results,
    "M4 NCC matchTemplate":      m4_results,
    "M5a Phase-corr [bnd hint]": m5a_results,
    "M5b Phase-corr [canny]":    m5b_results,
    "Oracle (true shift)":       oracle_results,
}

print("\n" + "="*90)
print("SUMMARY TABLE")
print("="*90)
header = f"{'Method':<28} {'Median IoU':>10} {'Mean IoU':>9} {'Median cerr':>12} {'Mean cerr':>10} {'Median t(ms)':>13}"
print(header)
print("-"*90)

for name, res in methods.items():
    ious  = [res[pn]["iou"]  for pn in truth_pns if pn in res]
    cerrs = [res[pn]["cerr"] for pn in truth_pns if pn in res]
    times = [res[pn]["time_ms"] for pn in truth_pns if pn in res]
    med_iou  = float(np.median(ious))
    mean_iou = float(np.mean(ious))
    med_cerr = float(np.median(cerrs))
    mean_cerr= float(np.mean(cerrs))
    med_t    = float(np.median(times))
    print(f"{name:<28} {med_iou:>10.3f} {mean_iou:>9.3f} {med_cerr:>11.1f}m {mean_cerr:>9.1f}m {med_t:>12.1f}")

print("-"*90)
print(f"{'Oracle uplift reference':<28} {'= max achievable IoU from pure translation'}")

# Per-plot detail table
print("\n" + "="*90)
print("PER-PLOT DETAIL")
print("="*90)
for pn in truth_pns:
    print(f"\n  Plot {pn}:")
    for name, res in methods.items():
        if pn not in res:
            continue
        r = res[pn]
        print(f"    {name:<28} IoU={r['iou']:.3f}  cerr={r['cerr']:.1f}m  "
              f"dx={r['dx_m']:.1f}m  dy={r['dy_m']:.1f}m  t={r['time_ms']:.1f}ms")

# ────────────────────────────────────────────────────────────────────
# CORRELATION: Does the method's own score predict IoU improvement?
# ────────────────────────────────────────────────────────────────────

print("\n" + "="*90)
print("SIGNAL QUALITY: Does method's internal score predict IoU vs truth?")
print("="*90)

from scipy.stats import spearmanr, pearsonr

iou_improvements = {
    "M2_overlap":   ([m2_results[p]["score"]    for p in truth_pns],
                     [m2_results[p]["iou"] - m0_results[p]["iou"] for p in truth_pns]),
    "M3_edge_score":([m3_results[p]["score"]    for p in truth_pns],
                     [m3_results[p]["iou"] - m0_results[p]["iou"] for p in truth_pns]),
    "M4_ncc_peak":  ([m4_results[p]["ncc_peak"] for p in truth_pns],
                     [m4_results[p]["iou"] - m0_results[p]["iou"] for p in truth_pns]),
    "M5a_psr":      ([m5a_results[p]["psr"]     for p in truth_pns],
                     [m5a_results[p]["iou"] - m0_results[p]["iou"] for p in truth_pns]),
    "M5b_psr":      ([m5b_results[p]["psr"]     for p in truth_pns],
                     [m5b_results[p]["iou"] - m0_results[p]["iou"] for p in truth_pns]),
}

for sig_name, (scores, improvements) in iou_improvements.items():
    if len(set(scores)) < 2 or len(set(improvements)) < 2:
        print(f"  {sig_name:<18}: insufficient variance")
        continue
    try:
        sp_corr, sp_p = spearmanr(scores, improvements)
        pe_corr, pe_p = pearsonr(scores, improvements)
        print(f"  {sig_name:<18}: Spearman={sp_corr:+.3f} (p={sp_p:.3f})  "
              f"Pearson={pe_corr:+.3f} (p={pe_p:.3f})")
    except Exception as e:
        print(f"  {sig_name:<18}: error — {e}")

# ────────────────────────────────────────────────────────────────────
# VISUALISE
# ────────────────────────────────────────────────────────────────────

print("\nGenerating experiment visualisation...")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

method_names_short = [
    "Official\n(no shift)",
    "Global\nMedian",
    "Bnd-raster\nGrid",
    "Canny\nGrid",
    "NCC\nTemplate",
    "Phase-corr\n[bnd]",
    "Phase-corr\n[canny]",
    "Oracle",
]
method_keys = [m0_results, m1_results, m2_results, m3_results,
               m4_results, m5a_results, m5b_results, oracle_results]

# IoU comparison per method
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot: median IoU per method
med_ious = [float(np.median([r[p]["iou"] for p in truth_pns])) for r in method_keys]
colors = ["#aaaaaa", "#4477aa", "#ee6677", "#228833",
          "#ccbb44", "#66ccee", "#aa3377", "#bbbbbb"]

ax = axes[0]
bars = ax.bar(method_names_short, med_ious, color=colors, edgecolor="white", linewidth=1.2)
ax.axhline(med_ious[0], color="#aaaaaa", ls="--", lw=1, label="Official baseline")
ax.set_ylim(0, 1.0)
ax.set_ylabel("Median IoU (higher = better)", fontsize=12)
ax.set_title("Median IoU across 6 truth plots by alignment method", fontsize=12, fontweight="bold")
for bar, val in zip(bars, med_ious):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.01, f"{val:.3f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticklabels(method_names_short, fontsize=9)

# Plot: median centroid error
med_cerrs = [float(np.median([r[p]["cerr"] for p in truth_pns])) for r in method_keys]

ax2 = axes[1]
bars2 = ax2.bar(method_names_short, med_cerrs, color=colors, edgecolor="white", linewidth=1.2)
ax2.axhline(med_cerrs[0], color="#aaaaaa", ls="--", lw=1, label="Official baseline")
ax2.set_ylabel("Median centroid error (m) — lower = better", fontsize=12)
ax2.set_title("Median centroid error across 6 truth plots", fontsize=12, fontweight="bold")
for bar, val in zip(bars2, med_cerrs):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.3, f"{val:.1f}m",
             ha="center", va="bottom", fontsize=9, fontweight="bold")
ax2.set_xticklabels(method_names_short, fontsize=9)

plt.tight_layout()
plt.savefig(str(FIG_DIR / "experiment_summary.png"), dpi=150, bbox_inches="tight")
plt.close()

# Per-plot heatmap
fig2, ax3 = plt.subplots(figsize=(14, 5))
iou_matrix = np.array([[r[p]["iou"] for p in truth_pns] for r in method_keys])
im = ax3.imshow(iou_matrix, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
ax3.set_xticks(range(len(truth_pns)))
ax3.set_xticklabels([f"Plot {p}" for p in truth_pns], fontsize=10)
ax3.set_yticks(range(len(method_names_short)))
ax3.set_yticklabels(method_names_short, fontsize=9)
ax3.set_title("IoU per plot per method (red=0, green=1)", fontsize=12, fontweight="bold")
for i in range(len(method_keys)):
    for j in range(len(truth_pns)):
        v = iou_matrix[i, j]
        ax3.text(j, i, f"{v:.2f}", ha="center", va="center",
                 fontsize=8, color="black" if 0.3 < v < 0.8 else "white")
plt.colorbar(im, ax=ax3)
plt.tight_layout()
plt.savefig(str(FIG_DIR / "experiment_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()

print(f"Saved: {FIG_DIR}/experiment_summary.png, {FIG_DIR}/experiment_heatmap.png")
print("\nDone.")
