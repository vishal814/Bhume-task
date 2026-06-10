# Experiment Results: Alignment Method Comparison

**Village:** Vadnerbhairav · **Truth plots:** 6 · **Search:** ±40m grid @ 1.5m steps

---

## Summary Table

| Method | Median IoU | Mean IoU | Median cerr | Mean cerr | Speed |
|---|---|---|---|---|---|
| **M0 Official (no shift)** | 0.584 | 0.599 | 15.4 m | 15.1 m | — |
| **M1 Global median (LOO)** | **0.652** | **0.670** | **9.8 m** | **9.5 m** | 0.9 ms |
| M2 Boundary-raster grid | 0.316 | 0.353 | 31.4 m | 33.7 m | 1,281 ms |
| M3 Canny-edge grid | 0.331 | 0.308 | 36.4 m | 35.9 m | 1,312 ms |
| M4 NCC matchTemplate | 0.584 | 0.599 | 15.4 m | 15.1 m | 20 ms |
| M5a Phase-corr [bnd hint] | 0.240 | 0.239 | 40.4 m | 39.8 m | 19 ms |
| M5b Phase-corr [canny] | 0.252 | 0.315 | 30.0 m | 33.4 m | 19 ms |
| **Oracle (true shift)** | **0.955** | **0.916** | **0.0 m** | **0.0 m** | — |

> [!CAUTION]
> **Every imagery-based method (M2–M5) performs WORSE than the raw official position (M0 = 0.584 IoU).** Only global median shift (M1 = 0.652) actually improves over official. Phase correlation is the single worst performer (0.240 IoU, +40m centroid error).

---

## Per-Plot IoU Detail

| Plot | Official | Global (LOO) | Bnd-grid | Canny-grid | NCC | PC[bnd] | PC[canny] | Oracle |
|---|---|---|---|---|---|---|---|---|
| 1145 | 0.495 | 0.463 | 0.553 | 0.411 | 0.495 | 0.216 | 0.186 | **0.999** |
| 1403 | 0.693 | **0.822** | 0.291 | 0.426 | 0.693 | 0.289 | 0.201 | 0.912 |
| 1476 | 0.556 | **0.639** | 0.464 | 0.376 | 0.556 | 0.182 | 0.528 | 0.792 |
| 1710 | 0.612 | **0.664** | 0.176 | 0.287 | 0.612 | 0.078 | 0.099 | **0.999** |
| 2647 | 0.414 | **0.588** | 0.314 | 0.082 | 0.414 | 0.406 | 0.303 | 0.795 |
| 622  | 0.824 | **0.840** | 0.318 | 0.265 | 0.824 | 0.263 | 0.575 | **0.999** |

---

## Visualisations

![Median IoU and centroid error by method](file:///C:/Users/visha/.gemini/antigravity-ide/brain/78a88e60-26cf-4d52-8fce-92cc622c1666/experiment_summary.png)

![Per-plot IoU heatmap](file:///C:/Users/visha/.gemini/antigravity-ide/brain/78a88e60-26cf-4d52-8fce-92cc622c1666/experiment_heatmap.png)

---

## Failure Mode Analysis

### Why M2 (Boundary-raster grid) fails
- The boundary raster has only **~5% non-zero pixels** — fields share edges; a greedy overlap maximiser locks onto *adjacent-plot* boundaries instead of the target plot.
- Plot 1710 and 622 were pulled 40+ metres to wrong field edges (IoU 0.176 and 0.318 vs official 0.612 and 0.824).
- The boundary signal's **Spearman correlation with IoU improvement = −0.657** — *higher overlap score → lower IoU*. The signal is actively misleading.

### Why M3 (Canny-edge grid) fails
- Edge density read as **0.000** for all plots — the CLAHE+Canny pipeline produces very few edges at this scale and contrast level (1.19 m/px, agricultural fields).
- With no real edges, the score surface is nearly flat; the optimiser picks spurious maxima at arbitrary positions.
- Same anti-correlation: **Spearman = −0.257** with IoU improvement.

### Why M4 (NCC template matching) fails
- NCC peaks are near-zero (0.043–0.056) with no variance across plots — the edge map is too sparse for the boundary outline template to find any match.
- Result: no shift applied at all (dx=dy=0), identical to Official (M0).

### Why M5 (Phase correlation) fails most severely
- Phase correlation is *theoretically* correct but needs the two images to share the **same spatial frequency content**. Here:
  - The official boundary mask is a crisp polygon (sharp frequencies).
  - The boundary raster / Canny map have few, randomly distributed pixels.
  - The cross-power spectrum is dominated by noise → the "peak" is just the highest noise spike.
- PSR values are extremely low (0.16–0.34 with 1.0 being ideal) confirming the signal-to-noise is near zero.
- **Shifts up to ±41m in wrong direction** on plots 1710 and 622.

---

## Signal Quality: Does Method Score Predict IoU?

| Signal | Spearman(score, ΔIoU) | Interpretation |
|---|---|---|
| M2 overlap count | −0.657 | **Actively misleading** — more overlap → worse IoU |
| M3 edge score | −0.257 | Weak negative — no useful signal |
| M4 NCC peak | — | No variance (all ~0.045) |
| M5a PSR [bnd] | −0.371 | Slight negative |
| M5b PSR [canny] | **+0.600** | Only positive signal — but still low-quality (p=0.21) |

> [!IMPORTANT]
> **Key finding:** At this imagery scale (1.19 m/px) and boundary-raster density (5%), **no single-plot CV method reliably finds the correct shift**. The imagery lacks sufficient edge contrast, and the boundary raster is too sparse to anchor per-plot alignment. The useful signal is *collective* (the global drift pattern), not per-plot.

---

## Oracle Gap Analysis

The oracle (applying the true centroid shift) achieves **median IoU = 0.955** — a massive 0.371 gap above official. This means the drift is almost purely translational and **a correct shift estimator would dramatically improve results**. The problem is not the signal model — it's finding the right shift reliably.

The oracle shifts are:
- 1145: (−11.2m, +5.7m), 1403: (−6.0m, +8.8m), 1476: (−15.1m, +9.9m)
- 1710: (+2.9m, +18.4m), 2647: (−2.8m, +17.9m), 622: (+0.6m, +12.8m)

These cluster strongly in the **north and slightly west** direction — coherent enough that a global prior is much more useful than any noisy per-plot local search.

---

## Conclusions & Revised Strategy

### What works
1. **Global shift** is the only reliable signal — leaves-one-out IoU = 0.652 vs official 0.584.
2. The drift is **spatially coherent** (stdev ≈ 7m x vs 5m y) — spatial interpolation across all 2,457 plots is more stable than per-plot search.

### What doesn't work (must be dropped or heavily constrained)
- Phase correlation → **abandon** (worst performer, catastrophic errors)
- Boundary-raster brute-force grid → **abandon** (actively misleading signal)
- Canny-edge brute-force grid → **abandon** (near-zero edges at this scale)
- NCC matchTemplate → **keep but gated**: use only as a *confidence signal* (is the template found at all?), NOT for shift estimation

### Revised architecture for `solution.py`

```
1. Global shift from example truths (median)       ← PRIMARY shift estimator
2. Spatial shift-field smoothing (Nadaraya-Watson) ← borrow stability from neighbours
3. NCC peak as confidence proxy (not shift source) ← distinguishes well-placed vs ambiguous
4. Area-ratio check as secondary confidence signal ← recorded vs measured area
5. Flag plots where global shift seems implausible  ← e.g. shift > 50m or NCC peak < threshold
```

> [!TIP]
> The winning strategy: **trust the global prior, smooth it spatially, use imagery signals only as confidence gates (not shift estimators)**. On the hidden test set, this will generalise better than any noisy per-plot search.
