"""Paired statistics for the disease-removal tables (make_latex_table.py --std).

Every method is scored on the SAME paired references, so methods are compared
on per-image DIFFERENCES, not on two independent means. Patches from one
patient are not independent, so by default the statistical unit is the
patient: per-image differences are averaged within each patient first, and
the test, its effect size and its n all refer to patients.

  load_aligned      per-image values of every run on the pair_ids all runs
                    share; patient ids checked (present, and identical across
                    runs for the same pair_id); non-numeric / non-finite
                    values kept as NaN and reported, never silently used.
  finite_mask       the pairs where EVERY run has a finite value (dropped
                    pairs are counted per run by the caller).
  to_unit           per-image differences -> per-patient mean differences
                    (unit='patient') or unchanged (unit='image').
  wilcoxon          scipy.stats.wilcoxon, two-sided, zero differences dropped
                    (zero_method='wilcox'); returns (p, n used).
  hodges_lehmann    median of the Walsh averages: the location estimate the
                    signed-rank test is about. Its sign gives the direction
                    of a significant difference, on the tested unit.
  holm              Holm step-down correction over a family of p-values.
  cluster_boot_ci   95% CI of the mean per-image difference, resampling
                    patients with replacement.
  pairwise          all pairwise tests of one metric, Holm over all pairs.
  rank_format       bold / italic from those tests (see its docstring).

Inputs are the per-image CSVs compare_runs.py writes to <out>/per_image/.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np


def _number(text):
    """float(text), or NaN for blank / non-numeric / non-finite values."""
    try:
        v = float(text)
    except (TypeError, ValueError):
        return float('nan')
    return v if math.isfinite(v) else float('nan')


def load_aligned(per_image_dir, runs, columns, split=None, require_patients=True):
    """Per-image values of `columns` for every run, on the pair_ids all runs share.

    Returns a dict: pair_ids, patients (array), values {run: {column: array,
    NaN where missing}}, n_own {run: rows of the split}, nonfinite {run:
    {column: count}}, report [lines]. Raises ValueError when patient ids
    disagree across runs, or are missing while require_patients is set.
    """
    data, n_own = {}, {}
    for name in runs:
        path = Path(per_image_dir) / f'{name}.csv'
        if not path.exists():
            raise FileNotFoundError(f'{path} (re-run compare_runs.py; it writes per_image/)')
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            missing = {'pair_id', 'patient_id', 'split', *columns} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f'{path}: missing columns {sorted(missing)}')
            rows = [r for r in reader if split in (None, 'pooled', r['split'])]
        dup = [p for p, c in Counter(r['pair_id'] for r in rows).items() if c > 1]
        if dup:
            raise ValueError(f'{path}: duplicate pair_id {dup[:5]}')
        data[name] = {r['pair_id']: r for r in rows}
        n_own[name] = len(rows)
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    if not common:
        raise ValueError(f'no pair_id is shared by all runs ({", ".join(runs)})')

    # ---- patient ids: present and identical across runs ---------------------
    patients, absent, conflicts = [], [], []
    for p in common:
        ids = {data[n][p]['patient_id'].strip() for n in runs} - {''}
        if len(ids) > 1:
            conflicts.append(f'{p}: {sorted(ids)}')
        if not ids:
            absent.append(p)
        patients.append(ids.pop() if len(ids) == 1 else '')
    if conflicts:
        raise ValueError(f'{len(conflicts)} pair_id(s) have different patient_id across runs, '
                         f'e.g. {conflicts[:5]}')
    if absent and require_patients:
        raise ValueError(f'{len(absent)} of {len(common)} pair_id(s) have no patient_id in any '
                         f'run (e.g. {absent[:5]}); patient-level tests need them '
                         '(or use --stat_unit image)')
    patients = np.array([pt or f'__image__{p}' for pt, p in zip(patients, common)])

    values = {n: {c: np.array([_number(data[n][p][c]) for p in common]) for c in columns}
              for n in runs}
    nonfinite = {n: {c: int((~np.isfinite(values[n][c])).sum()) for c in columns} for n in runs}
    per_patient = np.unique(patients, return_counts=True)[1]
    report = [
        f'{len(common)} paired references shared by all runs '
        f'(per run before alignment: {", ".join(f"{n} {n_own[n]}" for n in runs)})',
        f'{per_patient.size} patients; references per patient: min {per_patient.min()}, '
        f'median {int(np.median(per_patient))}, max {per_patient.max()}'
        + (f'; {len(absent)} reference(s) without patient_id, each its own unit' if absent else ''),
    ]
    return {'pair_ids': common, 'patients': patients, 'values': values, 'n_own': n_own,
            'nonfinite': nonfinite, 'report': report}


def finite_mask(values, runs, column):
    """Pairs where every run has a finite value of `column`."""
    return np.logical_and.reduce([np.isfinite(values[r][column]) for r in runs])


def patient_means(x, patients):
    """Mean of x within each patient, in a fixed patient order."""
    keys, inv = np.unique(patients, return_inverse=True)
    return np.bincount(inv, weights=x) / np.bincount(inv)


def to_unit(d, patients, unit):
    return patient_means(d, patients) if unit == 'patient' else np.asarray(d, dtype=float)


def wilcoxon(d):
    """Two-sided Wilcoxon signed-rank test (scipy) that the paired unit
    differences d are centred on 0. Zero differences are dropped
    (zero_method='wilcox'). Returns (p, number of non-zero differences)."""
    from scipy.stats import wilcoxon as _wilcoxon
    d = np.asarray(d, dtype=float)
    if not np.isfinite(d).all():
        raise ValueError('non-finite paired difference reached the test')
    n = int((d != 0).sum())
    if n == 0:
        return 1.0, 0
    res = _wilcoxon(d, zero_method='wilcox', alternative='two-sided')
    return float(res.pvalue), n


def hodges_lehmann(d):
    """Median of the Walsh averages (d_i + d_j) / 2, i <= j."""
    d = np.asarray(d, dtype=float)
    i, j = np.triu_indices(d.size)
    return float(np.median((d[i] + d[j]) / 2))


def holm(pvals):
    """Holm-adjusted p-values, same order as given."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cluster_boot_ci(d, patients, n_boot=10000, seed=0, level=0.95):
    """CI of the mean per-image difference, resampling patients."""
    keys, inv = np.unique(patients, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, keys.size, size=(n_boot, keys.size))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def pairwise(values, patients, runs, unit='patient', n_boot=10000, seed=0):
    """Every pair of runs, compared on the same aligned references.

    For each unordered pair (a, b), in `runs` order: per-image differences
    a - b, averaged within each patient (unit='patient'), two-sided Wilcoxon
    signed-rank test on those, and Holm correction jointly over ALL pairs of
    this metric. Returns {(a, b): dict(delta, ci, hl, n, p, p_adj)}; delta /
    ci are the mean per-image difference and its patient-bootstrap CI, hl the
    Hodges-Lehmann shift of the tested per-unit differences."""
    pairs = [(a, b) for i, a in enumerate(runs) for b in runs[i + 1:]]
    out = {}
    for a, b in pairs:
        diff = values[a] - values[b]
        du = to_unit(diff, patients, unit)
        p, n = wilcoxon(du)
        out[(a, b)] = dict(delta=float(diff.mean()), ci=cluster_boot_ci(diff, patients, n_boot, seed),
                           hl=hodges_lehmann(du), n=n, p=p)
    for pair, p_adj in zip(pairs, holm([out[q]['p'] for q in pairs])):
        out[pair]['p_adj'] = float(p_adj)
    return out


def outperforms(tests, a, b, alpha=0.05):
    """a significantly better than b (lower is better): Holm-adjusted p < alpha
    AND the tested per-unit shift of a - b is negative."""
    if (a, b) in tests:
        t, sign = tests[(a, b)], 1
    else:
        t, sign = tests[(b, a)], -1
    return t['p_adj'] < alpha and sign * t['hl'] < 0


def rank_format(values, tests, runs, alpha=0.05):
    """Bold / italic by the paired tests, ranking by mean (lower is better).

    bold    the lowest mean, if it significantly outperforms EVERY other run;
    italic  the second-lowest mean, if it significantly outperforms every
            lower-ranked run AND the lowest-mean run significantly
            outperforms it (otherwise first vs. second is not established).
    Returns (ranked runs, bold run or None, italic run or None)."""
    ranked = sorted(runs, key=lambda r: values[r].mean())
    first, rest = ranked[0], ranked[1:]
    bold = first if all(outperforms(tests, first, r, alpha) for r in rest) else None
    italic = None
    if len(ranked) > 1:
        second = ranked[1]
        if (outperforms(tests, first, second, alpha)
                and all(outperforms(tests, second, r, alpha) for r in ranked[2:])):
            italic = second
    return ranked, bold, italic
