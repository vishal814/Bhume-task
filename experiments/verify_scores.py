"""
verify_scores.py
================
Re-scores the existing predictions.geojson files for both villages
against their example_truths.geojson, then checks each claimed metric
exactly. No re-generation — pure read + score.
"""
import warnings
warnings.filterwarnings("ignore")

import os, sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if _HERE.name == "experiments" else _HERE
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)

from bhume import load, score
from bhume.io import read_predictions

VILLAGES = [
    ("data/Vadnerbhairav", "Vadnerbhairav", "predictions/vadnerbhairav_predictions.geojson"),
    ("data/Maltavadi",     "Maltavadi",     "predictions/maltavadi_predictions.geojson"),
]

CLAIMS = {
    "Vadnerbhairav": {
        "median_iou_pred":       (0.788,  0.005),   # (expected, tolerance)
        "median_centroid_err_m": (6.2,    0.2),
        "spearman_conf_vs_iou":  (0.829,  0.005),
    },
    "Maltavadi": {
        "median_iou_pred":       (0.671,  0.005),
        "median_centroid_err_m": (5.5,    0.2),
        "auc_accurate_vs_conf":  (1.0,    0.001),
    },
}

print("=" * 60)
print("SCORE VERIFICATION")
print("=" * 60)

all_pass = True

for vdir, label, pred_path in VILLAGES:
    village   = load(vdir)
    preds     = read_predictions(pred_path)
    sc        = score(preds, village)

    print(f"\n--- {label} ---")
    print(f"  Truth plots scored : {sc.n_truth}")
    print(f"  Corrected / flagged: {sc.n_corrected} / {sc.n_flagged}")
    print()

    claims = CLAIMS[label]
    for attr, (expected, tol) in claims.items():
        actual = getattr(sc, attr)
        if actual is None:
            status = "MISSING"
            ok     = False
        else:
            ok     = abs(actual - expected) <= tol
            status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False

        actual_str   = f"{actual:.3f}" if actual is not None else "None"
        expected_str = f"{expected:.3f}"
        tol_str      = f"+-{tol}"
        print(f"  [{status}]  {attr:<28} actual={actual_str:<8} "
              f"expected={expected_str}  tol={tol_str}")

    # also print every scorecard field for full transparency
    print()
    print("  Full scorecard:")
    for field in [
        "median_iou_pred", "median_iou_official", "median_improvement",
        "median_centroid_err_m", "accurate_rate", "improved_frac",
        "spearman_conf_vs_iou", "auc_accurate_vs_conf",
    ]:
        v = getattr(sc, field)
        vs = f"{v:.3f}" if isinstance(v, float) else str(v)
        print(f"    {field:<30} {vs}")

print()
print("=" * 60)
print(f"OVERALL: {'ALL CLAIMS VERIFIED' if all_pass else 'ONE OR MORE CLAIMS FAILED'}")
print("=" * 60)
