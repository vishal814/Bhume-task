# Key Architecture Decisions

Each decision below was reached through empirical validation or principled
reasoning, not assumption. Evidence is cited for every choice.

---

## 1. Global median shift as the primary alignment signal

**Decision:** Use the village-wide median of per-anchor shifts (dx, dy) as the
base correction applied to every plot.

**Why:** Empirical experiment on 6 Vadnerbhairav truth plots showed global
median shift is the *only* method that consistently improves IoU (median +0.068
over official). All imagery-based methods performed at or below the official
baseline.

**Alternatives rejected:**
- Boundary-raster overlap: Spearman(score, IoU) = −0.66. Actively misleading.
- Canny-edge grid: Edge density 0.3–1.2%. Score surface is numerically flat.
- NCC template matching: NCC peaks cluster at 0.043–0.056. No discriminative signal.
- Phase correlation: PSR 0.16–0.34. Produces shifts up to ±58 m. Catastrophic.

**Evidence file:** `experiments/experiment.py` + `experiments/experiment_results.md`

---

## 2. IDW spatial smoothing at 30% blend weight

**Decision:** Blend 30% IDW(power=2) + 70% global median rather than using
flat global median alone.

**Why:** Leave-one-out test over bandwidths 500–5000 m showed IDW power=2
yields +0.009 median IoU over flat global median. Small but consistent.
30% blend captures the spatial gradient without over-fitting to 6 anchors.

**Tradeoff considered:** Higher IDW weight risks over-fitting to anchor
positions. With 6 sparse anchors across 54 km², a heavy IDW weight would
produce large errors between anchors. 30% is the conservative choice.

**Evidence file:** `experiments/spatial_smoothing_test.py`

---

## 3. Geometry-only confidence signals (no imagery)

**Decision:** Confidence is computed from four geometry/cadastral-record signals
only. No imagery-derived features are used.

**Why:** Tested imagery-based signals (edge density, NCC peak, PSR) as
confidence proxies. Correlation with IoU was zero or negative on truth plots.
The four geometry signals (size, shape, area-ratio, proximity) collectively
achieve Spearman(conf, IoU) = 0.829 (p = 0.042).

**Signals and weights:**

| Signal | Weight | What it captures |
|---|---|---|
| Size score | 30% | Atypically small plots are often data anomalies |
| Shape score (Polsby-Popper) | 25% | Irregular shapes suggest data quality issues |
| Area consistency | 25% | Map area / (recorded area + pot_kharaba) near 1.0 |
| Proximity to anchor | 20% | Closer anchor → more reliable IDW-blended shift |

---

## 4. pot_kharaba_ha included in area denominator

**Decision:** When computing the area-consistency signal, add
`pot_kharaba_ha × 10,000` to `recorded_area_sqm` in the denominator.

**Why:** The cadastral record's `recorded_area_sqm` covers only cultivable land.
`pot_kharaba_ha` is uncultivable land in the same plot boundary. Excluding it
causes the computed area ratio to appear inflated (median 1.03×), as if the
mapped polygon is larger than the record. Including it brings the median to
1.01× — near-perfect agreement — which is semantically correct.

**Evidence:** Threshold sanity check, section 5: median ratio with pot_kharaba
= 1.0169, without = 1.0319.

---

## 5. Hard flagging thresholds

**Decision:** Four hard flags applied before confidence scoring:
- `area < 80 m²` → degenerate/null geometry
- `area/recorded ratio > 6×` → catastrophic map error
- `area/recorded ratio < 0.15×` → catastrophic map error
- `confidence < 0.28` → low-confidence correction withheld

**Why these thresholds are safe:**
- No truth plot falls within 0.46 of FLAG_CONF_MIN = 0.28
- Flag count is stable (37 ± ~5) across threshold sweep 0.10–0.50
- Area ratio extremes (>6×, <0.15×) affect fewer than 2% of plots
- All 6 Vadnerbhairav truth plots have confidence margin ≥ +0.46 above flag threshold

**Evidence file:** `experiments/threshold_sanity_check.py`

---

## 6. Restraint — no correction for flagged plots

**Decision:** Flagged plots return the official geometry unchanged, with
`status = "flagged"` and `confidence = null`. No shift is applied.

**Why:** The scoring rubric penalises *wrong* corrections more than
*no* correction. A confident wrong shift is worse than abstaining. Flagging
is the honest and risk-minimising response when signals are unreliable.

---

## 7. Generalisation to new villages (zero code changes)

**Decision:** The pipeline takes a village directory as its only argument.
No village-specific constants or hard-coded paths.

**Evidence:** Solution ran on Maltavadi with `uv run solution.py data/Maltavadi`
and no modifications. Shift direction completely different (+9.6 m east vs
−4.4 m northwest for Vadnerbhairav). Pipeline adapts from truth anchors
automatically. Median IoU improvement +0.161 on a village never seen during
development.
