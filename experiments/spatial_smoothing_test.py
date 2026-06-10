#!/usr/bin/env python3
"""
spatial_smoothing_test.py
=========================
Empirically test whether IDW spatial interpolation of the shift field
improves over the flat global median, using leave-one-out on 6 truth plots.

Outputs a decision: USE_SPATIAL_SMOOTHING = True/False, plus the optimal
IDW bandwidth parameter.
"""
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if _HERE.name == "experiments" else _HERE
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)

import numpy as np
import geopandas as gpd
from bhume import load

VILLAGE_DIR = "data/Vadnerbhairav"

village = load(VILLAGE_DIR)
truths = village.example_truths
utm = f"EPSG:{32600 + int((village.plots.geometry.iloc[0].centroid.x + 180) // 6) + 1}"

plots_utm  = village.plots.to_crs(utm)
truths_utm = truths.to_crs(utm)
truth_pns  = list(truths.index)

def _iou(a, b):
    if a.is_empty or b.is_empty: return 0.0
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 0.0

# ── collect truth centroids and shifts ──
pts  = np.array([[truths_utm.loc[p, "geometry"].centroid.x,
                  truths_utm.loc[p, "geometry"].centroid.y] for p in truth_pns])
offs = np.array([[plots_utm.loc[p,  "geometry"].centroid.x,
                  plots_utm.loc[p,  "geometry"].centroid.y] for p in truth_pns])
shifts = pts - offs   # shape (6, 2): col0=dx, col1=dy

print("Per-truth shifts (UTM metres):")
for i, pn in enumerate(truth_pns):
    print(f"  {pn}: dx={shifts[i,0]:+.1f}m  dy={shifts[i,1]:+.1f}m")
print()

def idw_estimate(query_xy, known_xys, known_shifts, power=2, bandwidth=None):
    """IDW shift estimate at query_xy from known samples."""
    dists = np.sqrt(((known_xys - query_xy)**2).sum(axis=1))
    if bandwidth is not None:
        w = np.exp(-0.5 * (dists / bandwidth)**2)
    else:
        w = 1.0 / (dists**power + 1e-6)
    w /= w.sum()
    return (w[:, None] * known_shifts).sum(axis=0)

# ── LOO test: global median vs IDW for several bandwidths ──
bandwidths = [500, 1000, 2000, 3000, 5000, None]  # metres; None = IDW power=2

print("Leave-one-out comparison:")
print(f"{'Method':<30} {'Median IoU':>10} {'Mean IoU':>10} {'Median cerr':>12}")
print("-"*64)

results = {}
from shapely.affinity import translate

for bw in bandwidths:
    ious, cerrs = [], []
    for i, pn in enumerate(truth_pns):
        # shift estimate from the OTHER 5
        other_idx = [j for j in range(len(truth_pns)) if j != i]
        other_xy  = pts[other_idx]
        other_sh  = shifts[other_idx]
        query_xy  = offs[i]

        if bw is None:
            est = idw_estimate(query_xy, other_xy, other_sh, power=2)
        else:
            est = idw_estimate(query_xy, other_xy, other_sh, bandwidth=bw)

        dx, dy = float(est[0]), float(est[1])
        off_g  = plots_utm.loc[pn, "geometry"]
        tru_g  = truths_utm.loc[pn, "geometry"]
        pred_g = translate(off_g, dx, dy)
        iou    = _iou(pred_g, tru_g)
        cerr   = pred_g.centroid.distance(tru_g.centroid)
        ious.append(iou);  cerrs.append(cerr)

    label = f"IDW bw={bw}m" if bw else "IDW power=2 (no bw)"
    results[str(bw)] = dict(med_iou=np.median(ious), mean_iou=np.mean(ious),
                            med_cerr=np.median(cerrs), ious=ious)
    print(f"  {label:<28} {np.median(ious):>10.3f} {np.mean(ious):>10.3f} {np.median(cerrs):>10.1f}m")

# ── global median (baseline) ──
ious_gm, cerrs_gm = [], []
for i, pn in enumerate(truth_pns):
    other_idx = [j for j in range(len(truth_pns)) if j != i]
    other_sh  = shifts[other_idx]
    dx, dy    = float(np.median(other_sh[:,0])), float(np.median(other_sh[:,1]))
    off_g     = plots_utm.loc[pn, "geometry"]
    tru_g     = truths_utm.loc[pn, "geometry"]
    pred_g    = translate(off_g, dx, dy)
    ious_gm.append(_iou(pred_g, tru_g));  cerrs_gm.append(pred_g.centroid.distance(tru_g.centroid))

print(f"  {'Global median (LOO)':<28} {np.median(ious_gm):>10.3f} "
      f"{np.mean(ious_gm):>10.3f} {np.median(cerrs_gm):>10.1f}m")
print()

# ── decision ──
best_bw = max(results, key=lambda k: results[k]["med_iou"])
best_med = results[best_bw]["med_iou"]
gm_med   = np.median(ious_gm)
margin   = best_med - gm_med

print(f"Best IDW bandwidth: {best_bw}m  →  median IoU = {best_med:.3f}")
print(f"Global median LOO:              →  median IoU = {gm_med:.3f}")
print(f"IDW margin over global median:  {margin:+.4f}")
print()
if margin > 0.005:
    print("DECISION: USE spatial smoothing (IDW improves by >0.005 IoU)")
    print(f"BEST_BANDWIDTH = {best_bw}")
else:
    print("DECISION: SKIP spatial smoothing — global median is sufficient")
    print("(margin too small to justify added complexity)")
