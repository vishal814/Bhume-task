# BhuMe Boundary Take-Home — Implementation Plan

## Problem Summary

Maharashtra's land records (cadastre) have plot boundaries that were digitised from old paper maps. When those maps were georeferenced to satellite imagery, a systematic offset was introduced — every plot sits **some metres away from where the land actually is on the ground**. The offset is mostly coherent (a single village-wide translation) but **not perfectly so** — each plot has a small residual misalignment on top of the global shift.

**The task:** Given each plot's official polygon, satellite imagery, and pre-computed boundary hints, predict its true on-ground polygon + a calibrated confidence.

---

## Data Analysis Findings

### Village: Vadnerbhairav (Nashik, Maharashtra)
| Property | Value |
|---|---|
| Total plots | 2,457 |
| Example truths | 6 plots |
| Village area | ~54 km² |
| Imagery | 7,552 × 8,680 px @ **1.19 m/px**, EPSG:3857 |
| Boundaries raster | 4,340 × 3,776 px @ **2.39 m/px**, binary (0/255) |
| Boundary coverage | ~5.2% non-zero pixels |

### Observed Drift (Official → Truth)
| Plot | dx (m) | dy (m) | dist (m) | IoU official |
|---|---|---|---|---|
| 622  | +0.6  | +12.8 | 12.8 | ~0.55 |
| 1145 | -11.2 | +5.7  | 12.5 | ~0.50 |
| 1403 | +19.6 | +18.7 | 27.1 | ~0.35 |
| 1476 | -14.7 | +10.6 | 18.1 | ~0.45 |
| 1710 | +2.9  | +18.4 | 18.6 | ~0.50 |
| 2647 | -12.4 | +4.4  | 13.2 | ~0.55 |

**Key insights:**
- **Median global shift:** dx=−5.3m, dy=+11.7m
- **dx stdev = 13.0m >> dy stdev = 6.1m** — east-west drift varies 2× more than north-south
- **Residuals after global shift:** 5–20m remain per plot — significant!
- Plot 1403 is a big outlier (27m drift vs. 12–18m for others) — local perturbation
- The error is **not just translation** — each plot has individual residual drift

### Baseline Weaknesses
The `global_median_shift` baseline:
1. Applies ONE shift to ALL plots — ignores per-plot local variation (±15m residual)
2. Assigns uniform confidence=0.5 — zero calibration signal
3. Moves every plot regardless of quality — hurts restraint score
4. Cannot detect plots where the global shift overshoots or misses

---

## Approach: Multi-Stage Classical CV Pipeline

### Why Classical CV (not ML)?
- Only 6 example truths → cannot train/fine-tune any model
- Assignment explicitly prefers classical CV first
- The boundary raster is a pre-computed hint from ML anyway
- Template matching + phase correlation are well-understood and robust

### Strategy Overview

```
Input plots (official)
    │
    ▼
Stage 1: Global Shift Estimation
    │   Use all 6 example truths → compute weighted median shift
    │   (baseline: dx=-5.3m, dy=+11.7m)
    ▼
Stage 2: Per-Plot Local Alignment (Phase Correlation / NCC)
    │   For each plot:
    │   a. Extract image patch (padded ~100m)
    │   b. Render official boundary mask into patch
    │   c. Extract boundary-hint patch (same window)
    │   d. Phase correlation between rendered-boundary and hint
    │   e. Refine with NCC template matching
    │   f. Compute alignment quality score
    ▼
Stage 3: Confidence Scoring
    │   Combine:
    │   - Peak-to-sidelobe ratio of phase correlation
    │   - NCC peak value (0–1)
    │   - Boundary edge coverage near shifted plot
    │   - Area ratio consistency check
    │   - Residual magnitude plausibility
    ▼
Stage 4: Flagging Decision
    │   Flag if:
    │   - confidence < threshold (0.35)
    │   - boundary coverage too sparse
    │   - shift exceeds plausible range (>50m)
    │   - alignment quality contradicts the shift
    ▼
Stage 5: Output
    predictions.geojson (corrected | flagged)
```

---

## Proposed Changes

### Core Algorithm: `solution.py` [NEW]

A single `solve(village_dir)` function that implements the complete pipeline:

#### Phase Correlation Alignment
1. For each plot, extract a padded image patch (100m padding → ~100px at 1.19m/px)
2. **Create reference mask** by rasterizing the official plot boundary (filled)
3. **Read boundary hint** for the same window from boundaries.tif
4. Apply phase correlation (FFT-based) to find the dominant shift between:
   - The rasterized official boundary shape
   - The boundary-hint field edges
5. Also try cross-correlation in a ±30px search window
6. Take the best shift from both methods

#### Local Refinement: Edge-Aware NCC
After phase correlation gives a coarse shift (~5m precision):
1. Extract Canny edges from imagery patch
2. Compute NCC between translated-boundary mask and edge map
3. Sweep ±5px around phase correlation peak → NCC refines to pixel accuracy (~1.2m)

#### Spatial Smoothing with Neighbors
Key insight: nearby plots should have similar drift (spatial continuity of the georeference error).
1. Build a KD-tree of all plot centroids
2. For each plot, weight neighbors' measured shifts by 1/distance
3. Use Gaussian-kernel spatial interpolation (Nadaraya-Watson) to estimate the smooth shift field
4. Blend local measurement with interpolated neighbor estimate based on confidence

#### Confidence Score (Calibrated)
```python
confidence = (
    0.40 * ncc_peak           # how well edges align
  + 0.25 * psr_score          # phase correlation peak sharpness  
  + 0.20 * boundary_coverage  # are there enough boundary hints nearby?
  + 0.15 * area_ratio_score   # area consistency with cadastre record
)
```
- **ncc_peak**: max NCC value at the optimal shift (0.0–1.0)
- **psr_score**: (peak - mean) / std of correlation surface (normalized to 0–1)
- **boundary_coverage**: fraction of shifted boundary perimeter with a nearby edge pixel
- **area_ratio_score**: how close the shifted polygon's area is to the recorded area

#### Flagging Logic
- Flag if `confidence < 0.35`
- Flag if no boundary signal (all-zero hint patch)
- Flag if best shift > 50m (implausible)
- Flag if shifted polygon clips imagery extent

---

## Files to Create

#### [NEW] `solution.py`
Main entry point:
```
uv run solution.py          # uses . as village dir (files at root)
uv run solution.py <path>   # explicit village dir
```
Produces `predictions.geojson` in the village dir.

#### [NEW] `evaluate.py`
Runs the solution, scores against example truths, prints Scorecard.

---

## Verification Plan

### Automated
```bash
uv run solution.py .
uv run evaluate.py .
```
Expected baseline to beat:
```
median IoU pred=0.71 vs official=0.61  (improvement=+0.11, improved 1.00)
```
**Target:**
- `median IoU pred > 0.75` (vs baseline 0.71)
- `median_improvement > +0.15`
- `Spearman(conf,IoU) > 0.3` (confidence tracks quality)
- `improved_frac = 1.0` (all truth plots are improved)

### Manual Checks
- Drift arrows for all truth plots should mostly align with correction vectors
- Confidence should be lower for outlier plot 1403 (large residual after global shift)
- Flagged plots should genuinely be low-confidence (no boundary signal, large shift)

---

## Open Questions

> [!IMPORTANT]
> **Q1: Village directory structure** — The provided files (input.geojson, imagery.tif, boundaries.tif, example_truths.geojson) are at the **root** of `d:\Bhume-task`, not inside `data/<village_slug>/`. The solution must handle both layouts (root-level and data/<slug>/).

> [!NOTE]
> **Q2: Restraint test set** — The scoring note says "restraint shows nothing here: the public sample has no already-correct control plots." So we should not over-optimize for restraint on the public sample, but must design the confidence system so that near-correct plots get low confidence (or are flagged) generically.

> [!TIP]
> **Q3: Generalization** — The solution must work on the second village (Malatavadi, Kolhapur) with 2,508 plots at ~0.6m/px. Finer resolution means more edge detail — phase correlation should work better there. No tuning allowed between villages.
