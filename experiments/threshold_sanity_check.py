#!/usr/bin/env python3
"""
threshold_sanity_check.py
=========================
Validates every flagging threshold in solution.py against the full
village population (2457 plots) and the 6 truth plots.

Checks:
  1.  Flag reason breakdown   — what caused each of the 37 flags
  2.  Confidence distribution — histogram + percentiles, are thresholds safe?
  3.  Truth-plot proximity    — would any truth plot be flagged at current thresholds?
  4.  Threshold sweep         — how flag count and truth-plot safety change as
                                FLAG_CONF_MIN sweeps 0.10 → 0.50
  5.  Area-ratio audit        — distribution of map/recorded area ratios;
                                are FLAG_AREA_MAX/MIN_RATIO cuts appropriate?
  6.  Tiny-plot audit         — distribution of plot areas near FLAG_MIN_AREA_M2
  7.  pot_kharaba correctness — does including pot_kharaba_ha in the total
                                recorded area actually improve area_cons scores?
  8.  Confidence vs IoU scatter — on truth plots; validates Spearman=0.829 visually
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from bhume import load, score
from pyproj import Transformer
from shapely.affinity import translate
from shapely.ops import transform as shp_transform

# ── locate project root (works from both root and experiments/ subdir) ────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if _HERE.name == "experiments" else _HERE
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)   # data files are relative to root

import solution as sol

VILLAGE_DIR = "data/Vadnerbhairav"
PRED_PATH   = "predictions/vadnerbhairav_predictions.geojson"
FIG_OUT     = Path("experiments/figures/threshold_sanity_check.png")
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)

print("=" * 68)
print("THRESHOLD SANITY CHECK")
print("=" * 68)

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────
village   = load(VILLAGE_DIR)
preds_gdf = gpd.read_file(PRED_PATH)
preds_gdf["plot_number"] = preds_gdf["plot_number"].astype(str)
preds_gdf = preds_gdf.set_index("plot_number", drop=False)

lon0      = float(village.plots.geometry.iloc[0].centroid.x)
utm       = sol._utm_crs(lon0)
plots_utm = village.plots.to_crs(utm)

# recompute confidence data (same function as solution.py)
global_dx, global_dy, anchor_xys, anchor_shifts = sol.estimate_shifts(village, utm)
areas_m2    = np.array([plots_utm.loc[p, "geometry"].area for p in plots_utm.index])
median_area = float(np.nanmedian(areas_m2))
conf_data   = sol.confidence_scores(plots_utm, anchor_xys, anchor_shifts, median_area)

truths_utm  = village.example_truths.to_crs(utm)
truth_pns   = list(village.example_truths.index)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Flag reason breakdown
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Flag reason breakdown (37 flagged plots)")
print("-" * 50)

flagged_plots = [(pn, cd) for pn, cd in conf_data.items() if cd["flagged"]]
reason_counts: dict[str, int] = {}
for pn, cd in flagged_plots:
    reason = cd["flag_reason"]
    # Bucket into categories
    if "invalid" in reason or "empty" in reason:
        cat = "Invalid/empty geometry"
    elif "degenerate" in reason:
        cat = f"Area < {sol.FLAG_MIN_AREA_M2:.0f} m2 (degenerate)"
    elif "area ratio" in reason and ">" in reason:
        cat = f"Map/rec ratio > {sol.FLAG_AREA_MAX_RATIO:.0f}x (way too large)"
    elif "area ratio" in reason and "<" in reason:
        cat = f"Map/rec ratio < {sol.FLAG_AREA_MIN_RATIO:.2f}x (way too small)"
    elif "low confidence" in reason:
        cat = f"Low confidence (< {sol.FLAG_CONF_MIN:.2f})"
    else:
        cat = "Other: " + reason[:40]
    reason_counts[cat] = reason_counts.get(cat, 0) + 1

for cat, n in sorted(reason_counts.items(), key=lambda x: -x[1]):
    print(f"  {n:>4}  {cat}")
print(f"  {'':>4}  -----------------------------------------")
print(f"  {sum(reason_counts.values()):>4}  TOTAL")

# Print low-confidence flagged plots detail
low_conf_flagged = [(pn, cd) for pn, cd in flagged_plots
                    if "low confidence" in cd["flag_reason"]]
if low_conf_flagged:
    print(f"\n  Low-confidence flagged plots detail:")
    print(f"  {'Plot':<10} {'Conf':>6}  {'size':>6} {'shape':>6} {'area_c':>6} {'prox':>6}")
    for pn, cd in sorted(low_conf_flagged, key=lambda x: x[1]["confidence"] or 1.0):
        c = cd["confidence"] or 0.0
        print(f"  {pn:<10} {c:>6.3f}  {cd['size_s']:>6.2f} {cd['shape_s']:>6.2f} "
              f"{cd['area_cons_s']:>6.2f} {cd['prox_s']:>6.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Confidence distribution
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Confidence distribution (corrected plots only)")
print("-" * 50)

all_confs = [cd["confidence"] for cd in conf_data.values()
             if not cd["flagged"] and cd["confidence"] is not None]
all_confs = np.array(all_confs)

percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
print(f"  N corrected : {len(all_confs)}")
print(f"  Mean        : {all_confs.mean():.4f}")
print(f"  Std         : {all_confs.std():.4f}")
print(f"  Min         : {all_confs.min():.4f}")
print(f"  Max         : {all_confs.max():.4f}")
print()
print(f"  Percentile breakdown:")
for p in percentiles:
    val = np.percentile(all_confs, p)
    bar = "#" * int(val * 40)
    marker = " <<< FLAG_CONF_MIN" if abs(val - sol.FLAG_CONF_MIN) < 0.02 else ""
    print(f"    p{p:>2}: {val:.4f}  {bar}{marker}")

print(f"\n  FLAG_CONF_MIN = {sol.FLAG_CONF_MIN}")
n_near_threshold = ((all_confs >= sol.FLAG_CONF_MIN) &
                    (all_confs < sol.FLAG_CONF_MIN + 0.05)).sum()
print(f"  Plots in [FLAG_CONF_MIN, FLAG_CONF_MIN+0.05): {n_near_threshold}")
print(f"  -> {'SAFE: threshold not in a dense cluster' if n_near_threshold < 30 else 'WARN: threshold sits in a dense cluster — sensitive to small changes'}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Truth-plot proximity to flag threshold
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Truth plots — confidence and flag status")
print("-" * 50)
print(f"  FLAG_CONF_MIN = {sol.FLAG_CONF_MIN}")
print(f"  {'Plot':<8} {'Conf':>6}  {'Margin':>8}  {'Status'}")
print(f"  {'':8} {'':6}  {'(above thres)':>8}")
safe = True
for pn in truth_pns:
    if pn not in conf_data:
        print(f"  {pn:<8} MISSING FROM CONF DATA")
        continue
    cd = conf_data[pn]
    if cd["flagged"]:
        status = "FLAGGED"
        safe = False
    else:
        conf   = cd["confidence"]
        margin = conf - sol.FLAG_CONF_MIN
        status = f"corrected  [margin={margin:+.3f}]"
        if margin < 0.05:
            status += " *** VERY CLOSE ***"
            safe = False
    print(f"  {pn:<8} {cd['confidence'] or 0.0:>6.3f}  {status}")

print(f"\n  Truth-plot safety: {'OK -- all truth plots corrected with margin > 0.05' if safe else 'WARNING -- one or more truth plots near flag threshold'}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Threshold sweep: FLAG_CONF_MIN from 0.10 to 0.50
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Threshold sweep: effect on flag count and truth-plot safety")
print("-" * 68)
print(f"  {'Threshold':>10}  {'N flagged':>10}  {'% flagged':>10}  {'Truth plots hit':>16}")
print(f"  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*16}")

sweep_vals = np.arange(0.10, 0.51, 0.02)
for thresh in sweep_vals:
    n_flagged_hard = sum(
        1 for cd in conf_data.values()
        if cd["flagged"] and "low confidence" not in cd.get("flag_reason", "")
    )
    n_flagged_soft = sum(
        1 for cd in conf_data.values()
        if not cd["flagged"] and cd["confidence"] is not None and cd["confidence"] < thresh
    ) + sum(
        1 for cd in conf_data.values()
        if cd["flagged"] and "low confidence" in cd.get("flag_reason", "")
        and (cd["confidence"] or 0.0) < thresh
    )
    total_flagged = n_flagged_hard + n_flagged_soft
    pct = 100 * total_flagged / len(conf_data)

    truth_hit = sum(
        1 for pn in truth_pns
        if pn in conf_data and not conf_data[pn]["flagged"]
        and conf_data[pn]["confidence"] is not None
        and conf_data[pn]["confidence"] < thresh
    )

    current = " <-- CURRENT" if abs(thresh - sol.FLAG_CONF_MIN) < 0.01 else ""
    warn    = " *** TRUTH HIT ***" if truth_hit > 0 else ""
    print(f"  {thresh:>10.2f}  {total_flagged:>10}  {pct:>9.1f}%  {truth_hit:>16}{current}{warn}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Area-ratio audit
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Area-ratio audit (map_area_utm / total_recorded_area)")
print("-" * 68)

ratios = []
null_recorded = 0
for pn in plots_utm.index:
    row     = village.plots.loc[pn]
    geom    = plots_utm.loc[pn, "geometry"]
    area_m2 = float(geom.area)
    rec     = row.get("recorded_area_sqm", None)
    pot     = row.get("pot_kharaba_ha",    None)

    def _isnan(v):
        try: return v != v
        except: return False

    if rec is None or _isnan(rec) or float(rec) <= 0:
        null_recorded += 1
        continue

    total_rec = float(rec)
    if pot is not None and not _isnan(pot) and float(pot) > 0:
        total_rec += float(pot) * 10_000

    ratios.append(area_m2 / total_rec)

ratios = np.array(ratios)
print(f"  Plots with valid recorded area : {len(ratios)} / {len(plots_utm)}")
print(f"  Plots with null/zero recorded  : {null_recorded}")
print()

buckets = [
    (0,    0.10,  "< 0.10x  (way too small)"),
    (0.10, 0.15,  "0.10-0.15x  (near FLAG_AREA_MIN_RATIO)"),
    (0.15, 0.50,  "0.15-0.50x  (somewhat small)"),
    (0.50, 2.00,  "0.50-2.00x  (NORMAL range)"),
    (2.00, 6.00,  "2.00-6.00x  (large, but accepted)"),
    (6.00, 10.0,  "6.00-10.0x  (near FLAG_AREA_MAX_RATIO)"),
    (10.0, 1e9,   "> 10x  (extreme)"),
]
for lo, hi, label in buckets:
    n = ((ratios >= lo) & (ratios < hi)).sum()
    marker = " <<< flagged" if lo >= sol.FLAG_AREA_MAX_RATIO or hi <= sol.FLAG_AREA_MIN_RATIO else ""
    marker = " <<< flagged" if lo >= sol.FLAG_AREA_MAX_RATIO else marker
    marker = " <<< flagged" if hi <= sol.FLAG_AREA_MIN_RATIO else marker
    print(f"  {n:>5}  {label}{marker}")

print()
print(f"  FLAG_AREA_MAX_RATIO = {sol.FLAG_AREA_MAX_RATIO}  ->  "
      f"{(ratios >= sol.FLAG_AREA_MAX_RATIO).sum()} plots would be hard-flagged")
print(f"  FLAG_AREA_MIN_RATIO = {sol.FLAG_AREA_MIN_RATIO}  ->  "
      f"{(ratios < sol.FLAG_AREA_MIN_RATIO).sum()} plots would be hard-flagged")

# pot_kharaba impact
ratios_no_pot = []
for pn in plots_utm.index:
    row     = village.plots.loc[pn]
    geom    = plots_utm.loc[pn, "geometry"]
    area_m2 = float(geom.area)
    rec     = row.get("recorded_area_sqm", None)
    if rec is None or _isnan(rec) or float(rec) <= 0:
        continue
    ratios_no_pot.append(area_m2 / float(rec))

ratios_no_pot = np.array(ratios_no_pot)
median_with    = float(np.median(ratios))
median_without = float(np.median(ratios_no_pot))
print(f"\n  pot_kharaba effect on median ratio:")
print(f"    Including pot_kharaba: median ratio = {median_with:.4f}")
print(f"    Ignoring  pot_kharaba: median ratio = {median_without:.4f}")
print(f"    Closer to 1.0 = {'WITH pot_kharaba' if abs(median_with-1)<abs(median_without-1) else 'WITHOUT pot_kharaba'}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Tiny-plot audit
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Tiny-plot audit (areas near FLAG_MIN_AREA_M2)")
print("-" * 68)

area_buckets = [(0, 50), (50, 80), (80, 150), (150, 300), (300, 500), (500, 1000)]
print(f"  FLAG_MIN_AREA_M2 = {sol.FLAG_MIN_AREA_M2} m2")
for lo, hi in area_buckets:
    n = ((areas_m2 >= lo) & (areas_m2 < hi)).sum()
    marker = " <<< flagged" if hi <= sol.FLAG_MIN_AREA_M2 else ""
    print(f"  {n:>5} plots  [{lo:>5} - {hi:>5}) m2{marker}")
n_above = (areas_m2 >= 1000).sum()
print(f"  {n_above:>5} plots  [1000+) m2")
print(f"\n  {(areas_m2 < sol.FLAG_MIN_AREA_M2).sum()} plots flagged by area threshold")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Confidence vs IoU scatter on truth plots
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Confidence vs IoU on truth plots")
print("-" * 68)

truth_confs, truth_ious_pred, truth_ious_off = [], [], []
for pn in truth_pns:
    if pn not in conf_data or conf_data[pn]["flagged"]:
        continue
    cd   = conf_data[pn]
    conf = cd["confidence"]

    # Get predicted IoU
    if pn not in preds_gdf.index:
        continue
    pred_geom_4326 = preds_gdf.loc[pn, "geometry"]
    pred_geom_utm  = gpd.GeoSeries([pred_geom_4326], crs="EPSG:4326").to_crs(utm).iloc[0]
    tru_geom_utm   = truths_utm.loc[pn, "geometry"]
    off_geom_utm   = plots_utm.loc[pn, "geometry"]

    iou_pred = sol._iou(pred_geom_utm, tru_geom_utm)
    iou_off  = sol._iou(off_geom_utm,  tru_geom_utm)

    truth_confs.append(conf)
    truth_ious_pred.append(iou_pred)
    truth_ious_off.append(iou_off)

    print(f"  Plot {pn:<6} conf={conf:.3f}  IoU_pred={iou_pred:.3f}  "
          f"IoU_off={iou_off:.3f}  delta={iou_pred-iou_off:+.3f}")

from scipy.stats import spearmanr, pearsonr
if len(truth_confs) >= 3:
    sp, sp_p = spearmanr(truth_confs, truth_ious_pred)
    pe, pe_p = pearsonr( truth_confs, truth_ious_pred)
    print(f"\n  Spearman(conf, IoU_pred) = {sp:.3f}  (p={sp_p:.3f})")
    print(f"  Pearson (conf, IoU_pred) = {pe:.3f}  (p={pe_p:.3f})")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Generate sanity-check figure
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Generating sanity-check figure...")

fig = plt.figure(figsize=(16, 10))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

# ── 8a: Confidence histogram ──────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.hist(all_confs, bins=60, color="#4477aa", edgecolor="white", linewidth=0.5,
         alpha=0.85, label="Corrected plots")
ax1.axvline(sol.FLAG_CONF_MIN, color="#ee3333", lw=2, ls="--",
            label=f"FLAG_CONF_MIN={sol.FLAG_CONF_MIN}")
ax1.axvline(np.median(all_confs), color="#228833", lw=1.5, ls=":",
            label=f"Median={np.median(all_confs):.3f}")
# Mark truth plots
for pn, c in zip(truth_pns, truth_confs):
    ax1.axvline(c, color="#ffaa00", lw=1.2, alpha=0.7)
ax1.axvline(0, color="#ffaa00", lw=1.5, label="Truth plot confidence", alpha=0.7)
ax1.set_xlabel("Confidence score", fontsize=11)
ax1.set_ylabel("Number of plots", fontsize=11)
ax1.set_title("Confidence distribution — all 2,420 corrected plots", fontsize=11, fontweight="bold")
ax1.legend(fontsize=9)
ax1.set_xlim(0, 1)

# ── 8b: Confidence vs IoU scatter ────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.scatter(truth_confs, truth_ious_pred, c="#4477aa", s=80, zorder=3, label="Pred IoU")
ax2.scatter(truth_confs, truth_ious_off,  c="#ee6677", s=60, marker="^", zorder=3,
            label="Official IoU")
for i, pn in enumerate(truth_pns):
    if i < len(truth_confs):
        ax2.annotate(pn, (truth_confs[i], truth_ious_pred[i]),
                     fontsize=8, ha="center", va="bottom",
                     xytext=(0, 5), textcoords="offset points")
ax2.set_xlabel("Confidence", fontsize=10)
ax2.set_ylabel("IoU", fontsize=10)
ax2.set_title(f"Conf vs IoU (Spearman={sp:.2f})", fontsize=10, fontweight="bold")
ax2.legend(fontsize=8)
ax2.set_xlim(0.6, 1.0)
ax2.set_ylim(0.3, 1.0)
ax2.grid(True, alpha=0.3)

# ── 8c: Area ratio histogram ──────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, :2])
log_ratios = np.log10(ratios.clip(0.01, 100))
ax3.hist(log_ratios, bins=80, color="#66ccee", edgecolor="white", linewidth=0.4, alpha=0.85)
ax3.axvline(np.log10(sol.FLAG_AREA_MIN_RATIO), color="#ee3333", lw=2, ls="--",
            label=f"FLAG_AREA_MIN_RATIO={sol.FLAG_AREA_MIN_RATIO} (log={np.log10(sol.FLAG_AREA_MIN_RATIO):.2f})")
ax3.axvline(np.log10(sol.FLAG_AREA_MAX_RATIO), color="#cc4400", lw=2, ls="--",
            label=f"FLAG_AREA_MAX_RATIO={sol.FLAG_AREA_MAX_RATIO} (log={np.log10(sol.FLAG_AREA_MAX_RATIO):.2f})")
ax3.axvline(0, color="#228833", lw=1.5, ls=":", label="Ratio = 1.0 (perfect match)")
ax3.set_xlabel("log10(utm_area / total_recorded_area)", fontsize=11)
ax3.set_ylabel("Number of plots", fontsize=11)
ax3.set_title("Area-ratio distribution (includes pot_kharaba in denominator)", fontsize=11, fontweight="bold")
ax3.legend(fontsize=9)

# ── 8d: Threshold sweep ────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
sweep_x, sweep_y, truth_hits = [], [], []
for thresh in np.arange(0.10, 0.55, 0.01):
    n_hard = sum(1 for cd in conf_data.values()
                 if cd["flagged"] and "low confidence" not in cd.get("flag_reason",""))
    n_soft = sum(1 for cd in conf_data.values()
                 if not cd["flagged"] and cd["confidence"] is not None
                 and cd["confidence"] < thresh)
    n_soft += sum(1 for cd in conf_data.values()
                  if cd["flagged"] and "low confidence" in cd.get("flag_reason","")
                  and (cd["confidence"] or 0.0) < thresh)
    sweep_x.append(thresh)
    sweep_y.append(n_hard + n_soft)
    th = sum(1 for pn in truth_pns
             if pn in conf_data and not conf_data[pn]["flagged"]
             and conf_data[pn]["confidence"] is not None
             and conf_data[pn]["confidence"] < thresh)
    truth_hits.append(th)

ax4_twin = ax4.twinx()
ax4.plot(sweep_x, sweep_y, color="#4477aa", lw=2, label="Total flagged")
ax4_twin.plot(sweep_x, truth_hits, color="#ee3333", lw=2, ls="--",
              label="Truth plots hit")
ax4.axvline(sol.FLAG_CONF_MIN, color="#228833", lw=1.5, ls=":",
            label=f"Current={sol.FLAG_CONF_MIN}")
ax4.set_xlabel("FLAG_CONF_MIN", fontsize=10)
ax4.set_ylabel("Total flagged plots", fontsize=10, color="#4477aa")
ax4_twin.set_ylabel("Truth plots flagged", fontsize=10, color="#ee3333")
ax4.set_title("Threshold sweep", fontsize=10, fontweight="bold")
ax4.legend(fontsize=8, loc="upper left")
ax4_twin.legend(fontsize=8, loc="center right")
ax4.grid(True, alpha=0.3)

plt.suptitle("Threshold Sanity Check -- Vadnerbhairav", fontsize=13, fontweight="bold", y=1.01)
plt.savefig(str(FIG_OUT), dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved {FIG_OUT}")

# ─────────────────────────────────────────────────────────────────────────────
# VERDICT
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 68)
print("VERDICT")
print("=" * 68)

n_truth_near = sum(
    1 for pn in truth_pns
    if pn in conf_data and not conf_data[pn]["flagged"]
    and conf_data[pn]["confidence"] is not None
    and (conf_data[pn]["confidence"] - sol.FLAG_CONF_MIN) < 0.05
)

checks = [
    ("FLAG_CONF_MIN=0.28 is in sparse region of confidence histogram",
     n_near_threshold < 30),
    ("No truth plot is within 0.05 of the flag threshold",
     n_truth_near == 0),
    ("FLAG_AREA_MAX/MIN_RATIO cut fewer than 2% of plots",
     (ratios >= sol.FLAG_AREA_MAX_RATIO).sum() + (ratios < sol.FLAG_AREA_MIN_RATIO).sum() < 0.02 * len(ratios)),
    ("FLAG_MIN_AREA_M2=80 cuts degenerate plots but not real small ones",
     (areas_m2 < sol.FLAG_MIN_AREA_M2).sum() < 50),
    ("pot_kharaba inclusion moves median ratio closer to 1.0",
     abs(median_with - 1.0) < abs(median_without - 1.0)),
    ("Spearman(conf, IoU) > 0.7 on truth plots",
     sp > 0.7),
]

all_pass = True
for desc, ok in checks:
    symbol = "PASS" if ok else "FAIL"
    print(f"  [{symbol}]  {desc}")
    if not ok:
        all_pass = False

print()
print(f"  Overall: {'ALL CHECKS PASS' if all_pass else 'SOME CHECKS FAILED -- review above'}")
