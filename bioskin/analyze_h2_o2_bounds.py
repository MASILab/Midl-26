#!/usr/bin/env python3
"""Find joint requested Hb/O2 lower bounds with >= target observed heuristic pass rate.
Run: python -m analyze_hb_o2_bounds --csv per_trial.csv --target 0.90
Only descriptive for the observed sample; no causal or population guarantee.
"""
import argparse
import csv
import html
import math
from collections import defaultdict
from pathlib import Path


def wilson(success, total, z=1.96):
    if not total:
        return (float('nan'), float('nan'))
    p = success / total
    denom = 1 + z*z/total
    center = (p + z*z/(2*total))/denom
    radius = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))/denom
    return center-radius, center+radius


def read_trials(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError('Empty CSV')
        reader.fieldnames = [html.unescape(k).replace('**', '').strip() for k in reader.fieldnames]
        needed = {'hb_requested','o2_requested','heuristic_pass','source_image','patient_id'}
        missing = needed - set(reader.fieldnames)
        if missing:
            raise ValueError(f'Missing CSV columns: {sorted(missing)}')
        rows = []
        skipped = 0
        for row in reader:
            try:
                if row.get('status', 'ok').strip() != 'ok':
                    skipped += 1
                    continue
                hb = float(row['hb_requested'])
                o2 = float(row['o2_requested'])
                passed = int(float(row['heuristic_pass']))
                if not (math.isfinite(hb) and math.isfinite(o2) and passed in (0,1)):
                    raise ValueError('Invalid numeric value')
                rows.append({'hb':hb,'o2':o2,'pass':passed,
                             'patch':row['source_image'],'patient':row['patient_id']})
            except (ValueError, TypeError, KeyError):
                skipped += 1
    return rows, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--target', type=float, default=.90)
    p.add_argument('--step', type=float, default=.025, help='Threshold grid step')
    p.add_argument('--min-trials', type=int, default=30)
    p.add_argument('--min-patches', type=int, default=5)
    p.add_argument('--min-patients', type=int, default=3)
    p.add_argument('--top', type=int, default=10)
    p.add_argument('--output', type=Path, default=None, help='Optional CSV of qualifying thresholds')
    a = p.parse_args()
    if not (0 < a.target <= 1 and 0 < a.step <= 1 and a.min_trials > 0 and a.min_patches > 0 and a.min_patients > 0):
        p.error('Invalid target, step, or support minimum')
    rows, skipped = read_trials(a.csv)
    if not rows:
        p.error('No valid trials')
    min_hb, min_o2 = min(r['hb'] for r in rows), min(r['o2'] for r in rows)
    max_hb, max_o2 = max(r['hb'] for r in rows), max(r['o2'] for r in rows)
    def thresholds(low, high):
        start = math.floor(low / a.step) * a.step
        return [round(start + i*a.step, 9) for i in range(int(math.ceil((high-start)/a.step))+1)]
    results = []
    for h in thresholds(min_hb,max_hb):
        for o in thresholds(min_o2,max_o2):
            sub = [r for r in rows if r['hb'] >= h and r['o2'] >= o]
            n = len(sub)
            patches = len({r['patch'] for r in sub})
            patients = len({r['patient'] for r in sub})
            if n < a.min_trials or patches < a.min_patches or patients < a.min_patients:
                continue
            successes = sum(r['pass'] for r in sub)
            rate = successes/n
            if rate + 1e-12 < a.target:
                continue
            lo, hi = wilson(successes,n)
            by_patch = defaultdict(list)
            for r in sub:
                by_patch[r['patch']].append(r['pass'])
            patch_rates = [sum(v)/len(v) for v in by_patch.values()]
            results.append(dict(hb_min=h,o2_min=o,pass_rate=rate,passes=successes,trials=n,
                                patches=patches,patients=patients,wilson_low=lo,wilson_high=hi,
                                patches_with_rate_at_least_target=sum(v >= a.target for v in patch_rates),
                                patch_mean_pass_rate=sum(patch_rates)/len(patch_rates)))
    # Lowest thresholds in both coordinates are a tradeoff: report nondominated frontier.
    frontier = [r for r in results if not any((s['hb_min'] <= r['hb_min'] and s['o2_min'] <= r['o2_min'] and
                                               (s['hb_min'] < r['hb_min'] or s['o2_min'] < r['o2_min'])) for s in results)]
    frontier.sort(key=lambda r:(r['hb_min']+r['o2_min'],r['hb_min'],r['o2_min']))
    print(f'Valid trials: {len(rows)}; skipped: {skipped}; unique patches: {len({r["patch"] for r in rows})}; patients: {len({r["patient"] for r in rows})}')
    print(f'Observed Hb: {min_hb:.4f}..{max_hb:.4f}; O2: {min_o2:.4f}..{max_o2:.4f}')
    print(f'Overall observed pass rate: {sum(r["pass"] for r in rows)/len(rows):.1%}')
    print(f'Criterion: >= {a.target:.1%}, >= {a.min_trials} trials, >= {a.min_patches} patches, >= {a.min_patients} patients')
    if not results:
        print('NO SUPPORTED JOINT LOWER BOUNDS FOUND. Do not infer that stronger changes guarantee success.')
        return
    print('\nLowest-threshold Pareto frontier (no single unique minimum may exist):')
    print(' Hb>=   O2>=   pass   n   patches patients  95% Wilson CI  patch-mean pass')
    for r in frontier[:a.top]:
        print(f'{r["hb_min"]:5.3f}  {r["o2_min"]:5.3f}  {r["pass_rate"]:5.1%} {r["trials"]:4d} {r["patches"]:7d} {r["patients"]:8d}  [{r["wilson_low"]:.1%},{r["wilson_high"]:.1%}]  {r["patch_mean_pass_rate"]:.1%}')
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(sorted(results,key=lambda r:(r['hb_min']+r['o2_min'],r['hb_min'])))
        print(f'All qualifying threshold combinations saved: {a.output}')
    print('\nWARNING: These are observed trial rates, not guaranteed future success. Trials from the same patch/patient are correlated.')
    print('The filter keeps only high Hb AND high O2 trials; it does not prove either variable causes the pass rate.')


if __name__ == '__main__':
    main()

