# AI Usage — Transcripts

AI assistants were used extensively throughout this project. This directory
documents what was discussed, what decisions were made, and why.

---

## How AI was used

### 1. Understanding the cadastral alignment problem

Used AI to work through the semantics of the 7/12 cadastre, understand why
paper-map georeferencing introduces a coherent per-village offset, and clarify
what "drift" means in the context of Maharashtra land records. This grounded
all subsequent design choices.

### 2. Exploring possible computer vision approaches

Brainstormed a range of alignment signals with AI before implementing any of
them: boundary-raster overlap, Canny-edge grid search, NCC template matching,
phase correlation, and global median shift. Each approach was evaluated on its
theoretical suitability before the empirical experiment was written.

### 3. Reviewing experimental results

After running `experiments/experiment.py`, the results were shared with AI to
interpret failure modes:
- Why boundary-raster search anti-correlates with IoU (Spearman = −0.66)
- Why Canny edges are flat noise at 1.19 m/px on agricultural fields
- Why phase correlation produces ±58 m errors (PSR 0.16–0.34)
- Why the oracle gap (+0.371 IoU) is real potential, not a ceiling

### 4. Stress-testing architecture decisions

Key decisions were challenged and justified through AI dialogue:
- Whether IDW smoothing was worth the added complexity (validated with LOO test)
- Whether confidence should use imagery signals (rejected — zero correlation with IoU)
- Whether `pot_kharaba_ha` should be included in recorded area (confirmed: moves median ratio from 1.03 → 1.01)
- Whether flagging thresholds were safe (swept 0.10–0.50, confirmed no truth plot within 0.46 of FLAG_CONF_MIN)

### 5. Refining the final confidence model

Iterated on the four confidence sub-signals (size, shape, area consistency,
proximity to anchor) and their weights. Confirmed Spearman(conf, IoU) = 0.829
on Vadnerbhairav truth plots, AUC = 1.0 on Maltavadi.

---

## Artifacts

| File | Contents |
|---|---|
| [`antigravity_notes.md`](antigravity_notes.md) | Antigravity IDE session summaries — key exchanges and reasoning |
| [`key_decisions.md`](key_decisions.md) | Architecture decisions with rationale, tradeoffs, and evidence |
