"""ITA (Individual Typology Angle) -> skin-tone category utilities.

Thresholds follow the Del Bino / Chardon convention and match the bins already
used in this project (bioskin/archive/experiment_ita_redness.py):

    Very light : ITA > 55
    Light      : 41 < ITA <= 55
    Intermediate: 28 < ITA <= 41
    Tan        : 10 < ITA <= 28
    Brown      : -30 <= ITA <= 10
    Dark       : ITA < -30

EDIT THESE FREELY. Every stage that needs a skin-tone category -- the FairDisCo
sensitive attribute (branch 2) and the MLP probe's target labels -- reads the
category from THIS file, so changing the numbers here changes the whole
pipeline consistently. (After editing, re-run training + the probe.)

Reference: Del Bino & Bernerd 2013; Chardon et al. 1991; Kinyanjui et al. 2019
("Fairness of Classifiers Across Skin Tones in Dermatology") use these same ITA
ranges to approximate Fitzpatrick I-VI.
"""
from __future__ import annotations
import math

# Ordered light -> dark. Index + 1 is the integer code (1..6).
CATEGORIES = ["Very light", "Light", "Intermediate", "Tan", "Brown", "Dark"]

# (name, lower_bound_exclusive) walked light -> dark; last one is the floor.
_BINS = [
    ("Very light", 55.0),
    ("Light", 41.0),
    ("Intermediate", 28.0),
    ("Tan", 10.0),
    ("Brown", -30.0),   # Brown is [-30, 10]; anything below -30 is Dark
]


def ita_category(ita: float):
    """Return the category name for an ITA value, or None if ita is NaN/None."""
    if ita is None:
        return None
    if isinstance(ita, float) and math.isnan(ita):
        return None
    if ita > _BINS[0][1]:
        return "Very light"
    if ita > _BINS[1][1]:
        return "Light"
    if ita > _BINS[2][1]:
        return "Intermediate"
    if ita > _BINS[3][1]:
        return "Tan"
    if ita >= _BINS[4][1]:
        return "Brown"
    return "Dark"


CAT_TO_CODE = {c: i + 1 for i, c in enumerate(CATEGORIES)}   # 1..6 (1-indexed!)
CODE_TO_CAT = {i + 1: c for i, c in enumerate(CATEGORIES)}
NUM_CATEGORIES = len(CATEGORIES)


def ita_code(ita: float):
    """1..6 skin-tone code (light->dark), or None. FairDisCo's train loop
    subtracts 1 internally, so branch-2 targets become 0..5."""
    cat = ita_category(ita)
    return CAT_TO_CODE[cat] if cat is not None else None


if __name__ == "__main__":
    for v in [83, 56, 55, 50, 41, 30, 11, 0, -30, -31, -60, float("nan")]:
        print(f"ITA {v!s:>6} -> {ita_category(v)!s:>12}  code={ita_code(v)}")
