# Antigravity IDE — Session Notes

**Tool:** Google DeepMind Antigravity IDE  
**Session ID:** `78a88e60-26cf-4d52-8fce-92cc622c1666`  
**Raw log:** `C:\Users\visha\.gemini\antigravity-ide\brain\78a88e60-26cf-4d52-8fce-92cc622c1666\.system_generated\logs\transcript.jsonl`

---

## Session summary

The full development arc was carried out in a single continuous Antigravity session.
Below are the major phases and key exchanges.

---

### Phase 1 — Problem understanding

Walked through the assignment contract and the 7/12 cadastre context.
Key clarification established early: drift is a *translational* artifact from
paper-map georeferencing, not a distortion or rotation. This ruled out affine
correction methods and focused the search on shift estimation.

Key exchange outcome: confirmed that `pot_kharaba_ha` (uncultivable land) must
be added to `recorded_area_sqm` when computing area-ratio confidence, because
the cadastral record includes it in the plot's total area even though the
cultivable polygon does not.

---

### Phase 2 — Experiment design and execution

Proposed the 5-method empirical comparison before writing any production code:

| Proposed | Rationale |
|---|---|
| Global median shift | Collective prior — most stable signal |
| Boundary-raster overlap | Uses the provided `boundaries.tif` hint |
| Canny-edge grid | Imagery edges as alignment signal |
| NCC template matching | Standard CV registration technique |
| Phase correlation | FFT-based sub-pixel shift estimation |

AI flagged early concern: at 1.19 m/px, agricultural field boundaries may not
have sufficient edge contrast for Canny or NCC. This prediction was confirmed
by the experiment (edge density 0.3–1.2%, NCC peaks 0.043–0.056).

---

### Phase 3 — Results interpretation

Experiment output reviewed with AI. Key interpretations:

**Boundary raster (Spearman = −0.66 with IoU improvement):**
The `boundaries.tif` is a coarse 5%-sparse binary raster. A greedy overlap
search locks onto *adjacent* plot edges rather than the target plot's true
boundary. Actively misleading.

**Canny / NCC (no improvement over official):**
The imagery at 1.19 m/px resolves ~1 field-width per pixel. Boundaries appear
as 1-pixel transitions with no discernible gradient. The score surface is
numerically flat.

**Phase correlation (worst method, up to 58 m error):**
Low PSR (0.16–0.34) indicates the cross-power spectrum is noise-dominated.
The peak location is random. Catastrophic.

**Global median shift (the only method that works):**
Leave-one-out median IoU: 0.652 vs official 0.584. Small but consistent.
The oracle gap (+0.371 IoU) confirms the geometric potential is real — the
problem is finding a reliable per-plot signal, not applying the shift.

---

### Phase 4 — IDW spatial smoothing decision

Leave-one-out test over bandwidths 500–5000 m. IDW power=2 yields +0.009
median IoU over flat global median. Marginal but consistent.

AI recommendation: include IDW at a conservative 30% blend weight to capture
the spatial gradient without over-fitting to the sparse anchor set (6 plots).
This was implemented as the final architecture.

---

### Phase 5 — Confidence model design

Four signals evaluated:

| Signal | Weight | Rationale |
|---|---|---|
| Size score | 30% | Small/atypical plots → less reliable shift |
| Shape score (Polsby-Popper) | 25% | Irregular plots often have data quality issues |
| Area consistency | 25% | Map area / recorded area — flags data errors |
| Proximity to anchor | 20% | Closer to truth anchor → more reliable IDW blend |

Imagery-based confidence signals were explicitly rejected after confirming zero
or negative correlation with IoU on truth plots. Every signal in the final
model is geometry-only and cadastral-record-only.

Final Spearman(conf, IoU) = 0.829 (p = 0.042) on Vadnerbhairav truth plots.

---

### Phase 6 — Threshold validation

Threshold sanity check swept FLAG_CONF_MIN from 0.10 to 0.50. No truth plot
falls within 0.46 of the flag boundary at the chosen threshold (0.28).
Flag count is stable (37 plots ± ~5) across the full sweep range.

---

### Phase 7 — Maltavadi generalisation

Solution ran on Maltavadi with zero code changes.
Shift direction completely different: +9.6 m east vs −4.4 m west/+11.4 m north
on Vadnerbhairav. The pipeline adapts automatically from the truth anchors.

Plot 1177 regression diagnosed: its true drift is only 4.2 m while the
2-anchor consensus is 12–14 m. With 3 truth samples the median is dominated by
the two-plot consensus. Expected and unavoidable with 3 anchors.
