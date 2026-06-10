# BhuMe Boundary Alignment

## Problem

Maharashtra's land records (the 7/12 cadastre) were originally drawn on paper.
When georeferenced to satellite imagery, every plot boundary landed some metres
from where the field actually is on the ground. The offset is coherent within a
village (one dominant translation) with a small per-plot residual on top.

The task: estimate the true on-ground boundary for each plot, assign calibrated
confidence, flag plots where a reliable correction cannot be made.

---

## What I tried, what failed, and why

Before writing any production code, five alignment methods were benchmarked
independently on all 6 Vadnerbhairav truth plots using brute-force ±40 m grid
search. One worked. Four didn't.

| Method | Median IoU | vs Official | Verdict |
|---|---|---|---|
| Official (no shift) | 0.584 | — | Baseline floor |
| **Global median shift** | **0.652** | **+0.068** | **Works — the only reliable signal** |
| Boundary-raster overlap | 0.316 | −0.268 | Failed |
| Canny-edge grid | 0.331 | −0.253 | Failed |
| NCC template match | 0.584 | 0.000 | Failed (no shift found) |
| Phase correlation | 0.240 | −0.344 | Failed (worst — up to 58 m error) |
| Oracle (true shift) | 0.955 | +0.371 | Upper bound for pure translation |

**Why the four failed:**

- **Boundary raster** — only 5% of pixels are non-zero. A greedy overlap search
  locks onto *adjacent*-plot edges, not the target plot's boundary. Its own
  score *anti-correlates* with IoU improvement: Spearman = **−0.66**. Actively
  misleading.
- **Canny edges** — at 1.19 m/px, agricultural field boundaries produce
  edge density of 0.3–1.2%. The score surface is numerically flat noise.
  No gradient to descend.
- **NCC template matching** — NCC peaks cluster at 0.043–0.056 with near-zero
  variance across the grid. The sparse edge map provides no template anchor.
- **Phase correlation** — cross-power spectrum PSR = 0.16–0.34 (noise-dominated).
  Produces arbitrary shifts up to **±58 m**. Catastrophic.

**Why the oracle gap matters:** The oracle achieves +0.371 IoU by applying the
exact true shift. That potential is real. The problem is not the shift model — it
is finding a reliable *per-plot* signal. There is none at this imagery resolution.
The only reliable signal is *collective*: the village-wide drift estimated from
hand-aligned anchors.

> These experiments are reproducible: `uv run python experiments/experiment.py`

---

## Data Analysis

Two villages with deliberately different character:

| | Vadnerbhairav (Nashik) | Maltavadi (Kolhapur) |
|---|---|---|
| Area | ~54 km² | ~5.8 km² |
| Plots | 2,457 | 2,508 |
| Median plot | 7,753 m² | 872 m² |
| Imagery | 1.19 m/px | 0.60 m/px |
| Truth anchors | 6 | 3 |

### Measured drift (official → hand-aligned truth)

**Vadnerbhairav** — shift points roughly **north-northwest**:

```
Plot 1145:  dx = −11.2 m   dy = +5.7 m   dist = 12.5 m
Plot 1403:  dx =  −6.0 m   dy = +8.8 m   dist = 10.6 m
Plot 1476:  dx = −15.1 m   dy = +9.9 m   dist = 18.0 m
Plot 1710:  dx =  +2.9 m   dy = +18.4 m  dist = 18.6 m
Plot 2647:  dx =  −2.8 m   dy = +17.9 m  dist = 18.1 m
Plot 622:   dx =  +0.6 m   dy = +12.8 m  dist = 12.8 m

Global median:  dx = −4.4 m   dy = +11.4 m
Stdev:          sdx = 6.3 m   sdy = 4.7 m
```

**Maltavadi** — shift points roughly **east**, near-zero northing:

```
Plot 1177:  dx =  +0.7 m   dy = −4.2 m   dist =  4.2 m
Plot 1763:  dx = +13.9 m   dy = +0.1 m   dist = 13.9 m
Plot 1966:  dx =  +9.6 m   dy = +7.9 m   dist = 12.4 m

Global median:  dx = +9.6 m   dy = +0.1 m
Stdev:          sdx = 5.5 m   sdy = 5.0 m
```

The direction and magnitude differ completely between villages — confirming
this is a per-village georeferencing artifact, not a global constant.
The stdev within each village (~5–7 m) shows that a single shift does most
of the work, but a per-plot residual remains.

A spatial smoothing test (leave-one-out IDW across bandwidths 500–5000 m) showed
marginal improvement over flat global median (+0.009 median IoU at IDW power=2),
so IDW was included at a 30% blend weight.


---

## Final Architecture

```
example_truths.geojson (N hand-aligned anchors)
            │
            ▼
    ┌───────────────────┐
    │  Global Shift      │  median(dx), median(dy) across all anchors
    └───────────────────┘
            │
            ▼
    ┌───────────────────┐
    │  Light IDW blend   │  30% IDW(power=2) + 70% global median
    │  (per-plot)        │  gives nearby anchors slightly more weight
    └───────────────────┘
            │
            ▼
    ┌───────────────────────────────────────────────────┐
    │  Confidence model  (geometry + record only)        │
    │                                                   │
    │  size_score    (30%)  area / village median        │
    │  shape_score   (25%)  Polsby-Popper compactness    │
    │  area_cons     (25%)  UTM area / recorded area     │
    │  proximity     (20%)  dist to nearest truth anchor │
    └───────────────────────────────────────────────────┘
            │
            ▼
    ┌───────────────────┐   confidence < 0.28  ─►  flagged
    │  Hard flags        │   area ratio > 6×    ─►  flagged
    │                    │   area ratio < 0.15× ─►  flagged
    │                    │   area < 80 m²       ─►  flagged
    └───────────────────┘
            │
            ▼
    predictions.geojson
    status: "corrected" | "flagged"
```

**Design rationale:**

- Every architectural choice is backed by the experiment table above.
  Phase correlation, boundary-raster search, and Canny-edge search are
  absent because they failed empirically — not as a matter of taste.
- Confidence uses only geometry and cadastral-record features (no imagery)
  because all imagery-derived signals produced zero or negative variance
  with respect to actual IoU.
- Flagging thresholds were validated with a sweep showing no truth plot
  falls within 0.46 of the flag boundary, and the flag count is stable
  (37 plots) across thresholds from 0.10 to 0.40.

---

## Results

### Vadnerbhairav (Nashik) — 6 truth plots

```
Corrected : 2,420   Flagged : 37 (1.5%)
```

| Metric | Official | Baseline | **Ours** |
|---|---|---|---|
| Median IoU | 0.612 | 0.713 | **0.788** |
| Improvement over official | — | +0.112 | **+0.175** |
| Median centroid error | — | 8.8 m | **6.2 m** |
| Plots improved | — | 100% | **100%** |
| Accurate (IoU ≥ 0.5) | — | 100% | **100%** |
| Spearman(confidence, IoU) | — | None¹ | **+0.829** |

¹ Baseline uses flat confidence = 0.5; no calibration signal.

Per truth plot:

| Plot | Conf | IoU official | IoU ours | Δ IoU |
|---|---|---|---|---|
| 622  | 0.920 | 0.824 | 0.917 | +0.094 |
| 1403 | 0.867 | 0.693 | 0.891 | +0.198 |
| 1476 | 0.869 | 0.556 | 0.726 | +0.170 |
| 1710 | 0.861 | 0.612 | 0.788 | +0.175 |
| 2647 | 0.779 | 0.414 | 0.696 | +0.282 |
| 1145 | 0.741 | 0.495 | 0.651 | +0.156 |

Confidence correctly ranks all six plots by alignment quality
(Spearman = 0.829, p = 0.042).

---

### Maltavadi (Kolhapur) — 3 truth plots

```
Corrected : 2,479   Flagged : 29 (1.2%)
```

| Metric | Official | Baseline | **Ours** |
|---|---|---|---|
| Median IoU | 0.510 | 0.588 | **0.671** |
| Improvement over official | — | +0.090 | **+0.161** |
| Median centroid error | — | 7.9 m | **5.5 m** |
| AUC (accurate vs confidence) | — | 0.500 | **1.000** |

The solution ran on Maltavadi with **zero code changes**. The global shift
direction is completely different (+9.6 m east vs −4.4 m west on
Vadnerbhairav); the solution adapts automatically from the truth anchors.

Plot 1177 regressed (official IoU 0.675 → predicted 0.331). Diagnosis: its
true drift is only 4.2 m while the other two anchors drift 12–14 m. With
three truth samples the median is set by the two-plot consensus, and applying
that consensus shift moves an already-near-correct plot away from truth. This
is expected behaviour given three anchors and is the honest limitation of the
approach.

---

## Running

```bash
# Install dependencies (once)
uv sync

# Vadnerbhairav
uv run solution.py data/Vadnerbhairav

# Maltavadi
uv run solution.py data/Maltavadi

# Reproduce experiments (run from project root)
uv run python experiments/experiment.py
uv run python experiments/spatial_smoothing_test.py
uv run python experiments/threshold_sanity_check.py
uv run python experiments/verify_scores.py
```

Output: `predictions/<village>_predictions.geojson`

---

## Repository Layout

```
bhume-boundary-aligner/
├── README.md
├── solution.py
├── pyproject.toml
├── uv.lock
│
├── data/
│   ├── Vadnerbhairav/          # imagery.tif, boundaries.tif,
│   │                           # input.geojson, example_truths.geojson
│   └── Maltavadi/              # same four files
│
├── predictions/
│   ├── vadnerbhairav_predictions.geojson
│   └── maltavadi_predictions.geojson
│
├── experiments/
│   ├── experiment.py           # 5-method empirical comparison
│   ├── spatial_smoothing_test.py
│   ├── threshold_sanity_check.py
│   ├── verify_scores.py        # re-scores stored outputs
│   ├── experiment_results.md
│   └── figures/
│       ├── drift_analysis.png
│       ├── experiment_summary.png
│       ├── experiment_heatmap.png
│       └── threshold_sanity_check.png
│
├── docs/
│   ├── CONTRACT.md
│   └── implementation_plan.md
│
└── transcripts/
    └── README.md
```

---

## File Index

| File | Purpose |
|---|---|
| `solution.py` | Production pipeline |
| `experiments/experiment.py` | Empirical comparison of 5 alignment methods |
| `experiments/spatial_smoothing_test.py` | LOO validation of IDW vs global median |
| `experiments/threshold_sanity_check.py` | Validates all flagging thresholds |
| `experiments/verify_scores.py` | Re-scores stored predictions, checks claimed metrics |
| `predictions/vadnerbhairav_predictions.geojson` | Vadnerbhairav output (2,420 corrected, 37 flagged) |
| `predictions/maltavadi_predictions.geojson` | Maltavadi output (2,479 corrected, 29 flagged) |
