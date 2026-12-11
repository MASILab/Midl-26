#!/usr/bin/env python3
"""Quality control of the candidate pool, then the five configurations (CPU only).

QC thresholds come from OUT/reference.csv (no-swap reconstructions of the training
patches), per target tone group when that group has >= --min_ref reference patches,
else pooled over both groups:
  check     applies to                 accept if                      reference patches
  tone      every candidate            healthy-skin ITA on the target group's side of 28 deg
                                       (one-sided: the darkest outputs are never rejected)
  vis_dice  erythema candidates        >= p10 (--pct_sim)             erythema with a mask
  ssim_s    pig, dis (T not swapped)   >= p10                         all
  ita_diff  tex, dis (P not swapped)   <= p90 (--pct_err)             all
  resid     healthy candidates         <= p90                         healthy
Thresholds are never relaxed. A configuration that lacks accepted candidates makes this
script write OUT/need.json and exit 3 (run.sh then generates another round); with --final
it is logged as failed (insufficient pool) and not written.

Configurations (cells and counts = balanced_anylabel's; each candidate at most once per
configuration; a source may recur with different donors):
  qc_balanced_p    pig only
  qc_balanced_pt   pig / tex halves
  qc_balanced_ptd  erythema cells pig / tex / dis thirds; healthy cells pig / tex halves
  qc_adaptive_pt   distribution-guided draws from accepted pig + tex candidates
  qc_adaptive_ptd  distribution-guided draws from accepted pig + tex + dis candidates
Balanced draws are uniform within each (cell, mode). Adaptive, per cell (g, y) with k
additions: descriptors hita, texture (bins: quintiles of group g's training patches) and,
for erythema cells, contrast (quintiles of group g's annotated erythema patches) and
coverage (quintiles of all annotated erythema patches). Target per bin = 0.2 x (real
patches of the cell with that descriptor + k); deficit = max(0, target - count), counts
starting from the cell's real patches. Each draw picks an accepted candidate with
probability proportional to the sum over descriptors of the deficit of its bin, then adds
it to the counts; when no remaining candidate fills a deficit, draws are uniform. The
swap-type mix is whatever this produces.

Writes OUT/thresholds.json, OUT/candidates_qc.csv (every candidate, measures, accepted,
reasons), OUT/qc_acceptance.csv, OUT/qc_report.md (acceptance per swap type and tone group,
by lesion contrast / coverage / ITA quintile, with flags), OUT/<config>/aug/aug_list.csv,
OUT/configs.json, OUT/configs_summary.csv (counts and P/T/D shares per cell),
OUT/distributions.csv and OUT/figures/distributions_<config>.png (descriptor bins before /
after augmentation).
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'aug_pipeline'))
from plan import allocate, patient_groups                      # noqa: E402

CUT = 28.0
CONFIGS = ['qc_balanced_p', 'qc_balanced_pt', 'qc_balanced_ptd', 'qc_adaptive_pt', 'qc_adaptive_ptd']
ALLOWED = {'qc_balanced_p': ('pig',), 'qc_balanced_pt': ('pig', 'tex'), 'qc_balanced_ptd': ('pig', 'tex', 'dis'),
           'qc_adaptive_pt': ('pig', 'tex'), 'qc_adaptive_ptd': ('pig', 'tex', 'dis')}
DESC = {'0': ('hita', 'texture'), '1': ('hita', 'texture', 'contrast', 'coverage')}


def fnum(x):
    return float(x) if x not in ('', None) else None


def split_counts(k, modes):
    return {m: k // len(modes) + (i < k % len(modes)) for i, m in enumerate(modes)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--frac', type=float, default=0.2)
    ap.add_argument('--pct_sim', type=float, default=10)
    ap.add_argument('--pct_err', type=float, default=90)
    ap.add_argument('--min_ref', type=int, default=50)
    ap.add_argument('--mult', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--final', action='store_true', help='no more rounds: log shortfalls as failures')
    a = ap.parse_args()
    out = Path(a.out)

    # ---- cells (= plan.py balanced_anylabel)
    train = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == 'train']
    grp = patient_groups(train)
    counts = Counter((grp[r['patient_id']], r['label']) for r in train)
    extra, _ = allocate(dict(counts), round(a.frac * len(train)))
    extra = {f'{g}/{y}': k for (g, y), k in extra.items()}

    # ---- thresholds
    ref = list(csv.DictReader(open(out / 'reference.csv', newline='')))
    spec = {'vis_dice': (lambda r: r['label'] == '1' and r['vis_dice'] != '', a.pct_sim, '>='),
            'ssim_s': (lambda r: True, a.pct_sim, '>='),
            'ita_diff': (lambda r: True, a.pct_err, '<='),
            'resid': (lambda r: r['label'] == '0', a.pct_err, '<=')}
    thr = {}
    for k, (use, pct, op) in spec.items():
        thr[k] = {'percentile': pct, 'accept_if': op}
        pooled = [float(r[k]) for r in ref if use(r)]
        for g in ('light', 'dark'):
            v = [float(r[k]) for r in ref if use(r) and r['group'] == g]
            src, vals = ('group', v) if len(v) >= a.min_ref else ('pooled', pooled)
            thr[k][g] = {'value': float(np.percentile(vals, pct)), 'n_ref': len(vals), 'reference': src}
    thr['tone'] = {'light': f'hita > {CUT}', 'dark': f'hita <= {CUT}'}
    (out / 'thresholds.json').write_text(json.dumps(thr, indent=1))

    # ---- QC of every candidate
    cand = []
    for f in sorted((out / 'candidates').glob('round_*/candidates.csv')):
        cand += list(csv.DictReader(open(f, newline='')))
    assert cand, 'no candidates'
    for c in cand:
        g, why = c['group'], []
        if (float(c['hita']) > CUT) != (g == 'light'):
            why.append('tone')
        checks = []
        if c['label'] == '1':
            checks.append('vis_dice')
        if c['mode'] in ('pig', 'dis'):
            checks.append('ssim_s')
        if c['mode'] in ('tex', 'dis'):
            checks.append('ita_diff')
        if c['label'] == '0':
            checks.append('resid')
        for k in checks:
            v, t = fnum(c[k]), thr[k][g]['value']
            if v is None or (v < t if thr[k]['accept_if'] == '>=' else v > t):
                why.append(k)
        c['accepted'] = int(not why)
        c['reasons'] = ';'.join(why)
    with open(out / 'candidates_qc.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cand[0]))
        w.writeheader()
        w.writerows(cand)

    # ---- acceptance report
    reasons = ['tone', 'vis_dice', 'ssim_s', 'ita_diff', 'resid']
    acc_rows, flags = [], []
    by = defaultdict(list)
    for c in cand:
        by[(c['mode'], c['cell'])].append(c)
    for (mode, cell), cs in sorted(by.items()):
        n, k = len(cs), sum(c['accepted'] for c in cs)
        acc_rows.append({'mode': mode, 'cell': cell, 'n': n, 'accepted': k, 'rate': round(k / n, 4),
                         **{f'rejected_{r}': sum(r in c['reasons'].split(';') for c in cs) for r in reasons}})
    rate = {(r['mode'], r['cell']): r['rate'] for r in acc_rows}
    for (mode, cell), rt in rate.items():
        g, y = cell.split('/')
        o = rate.get((mode, f'{"light" if g == "dark" else "dark"}/{y}'))
        if g == 'dark' and o and rt < 0.8 * o:
            flags.append(f'{mode} {cell}: acceptance {rt:.2f} < 0.8 x light/{y} ({o:.2f})')
    with open(out / 'qc_acceptance.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(acc_rows[0]))
        w.writeheader()
        w.writerows(acc_rows)

    def edges(vals):
        v = np.asarray([x for x in vals if x is not None], float)
        return np.quantile(v, [0.2, 0.4, 0.6, 0.8])

    E = {}
    for g in ('light', 'dark'):
        rg = [r for r in ref if r['group'] == g]
        E[(g, 'hita')] = edges([float(r['hita_real']) for r in rg])
        E[(g, 'texture')] = edges([float(r['texture_real']) for r in rg])
        E[(g, 'contrast')] = edges([fnum(r['contrast_real']) for r in rg if r['label'] == '1' and r['has_mask'] == '1'])
        E[(g, 'coverage')] = edges([float(r['coverage_real']) for r in ref if r['label'] == '1' and r['has_mask'] == '1'])
    binof = lambda g, d, v: int(np.searchsorted(E[(g, d)], v, side='right'))

    strat = []                                   # acceptance by descriptor quintile
    for cell in sorted({c['cell'] for c in cand}):
        g, y = cell.split('/')
        cs = [c for c in cand if c['cell'] == cell]
        overall = np.mean([c['accepted'] for c in cs])
        for d in DESC[y]:
            for b in range(5):
                q = [c for c in cs if fnum(c[d]) is not None and binof(g, d, float(c[d])) == b]
                if not q:
                    continue
                rt = float(np.mean([c['accepted'] for c in q]))
                strat.append((cell, d, b + 1, len(q), rt))
                if d in ('contrast', 'hita') and b == 0 and len(q) >= 20 and rt < 0.8 * overall:
                    flags.append(f'{cell}: lowest {d} quintile ({"subtlest lesions" if d == "contrast" else "darkest skin"}) '
                                 f'acceptance {rt:.2f} < 0.8 x the cell\'s {overall:.2f}')

    # ---- configurations
    rng0 = np.random.default_rng(a.seed)
    acc = defaultdict(list)
    for c in cand:
        if c['accepted']:
            acc[(c['cell'], c['mode'])].append(c)
    refcell = defaultdict(list)
    for r in ref:
        refcell[f'{r["group"]}/{r["label"]}'].append(r)

    def real_val(r, d):                         # lesion descriptors only for annotated patches
        if d in ('contrast', 'coverage'):
            return fnum(r[f'{d}_real']) if r['has_mask'] == '1' else None
        return float(r[f'{d}_real'])

    need, failed, chosen = {}, {}, {}
    for ci, conf in enumerate(CONFIGS):
        rng = np.random.default_rng([a.seed, ci])
        pick, short = [], []
        for cell, k in sorted(extra.items()):
            if k == 0:
                continue
            g, y = cell.split('/')
            modes = tuple(m for m in ALLOWED[conf] if m != 'dis' or y == '1')
            if conf.startswith('qc_balanced'):
                for m, n in split_counts(k, modes).items():
                    pool = acc[(cell, m)]
                    if len(pool) < n:
                        short.append((cell, m, n, len(pool)))
                        continue
                    pick += [pool[i] for i in rng.choice(len(pool), n, replace=False)]
            else:
                pool = [c for m in modes for c in acc[(cell, m)]]
                if len(pool) < k:
                    short += [(cell, m, k, len(pool)) for m in modes]
                    continue
                ds = DESC[y]
                real = {d: [v for v in (real_val(r, d) for r in refcell[cell]) if v is not None] for d in ds}
                cnt = {d: np.bincount([binof(g, d, v) for v in real[d]], minlength=5).astype(float) for d in ds}
                tgt = {d: 0.2 * (len(real[d]) + k) for d in ds}
                B = np.array([[binof(g, d, float(c[d])) for d in ds] for c in pool])
                left = np.ones(len(pool), bool)
                for _ in range(k):
                    w = np.zeros(len(pool))
                    for j, d in enumerate(ds):
                        w += np.maximum(0, tgt[d] - cnt[d])[B[:, j]]
                    w[~left] = 0
                    p = w / w.sum() if w.sum() > 0 else left / left.sum()
                    i = int(rng.choice(len(pool), p=p))
                    left[i] = False
                    for j, d in enumerate(ds):
                        cnt[d][B[i, j]] += 1
                    pick.append(pool[i])
        if short:
            failed[conf] = [{'cell': c, 'mode': m, 'needed': n, 'accepted': h} for c, m, n, h in short]
            for c, m, n, h in short:
                need[f'{c}|{m}'] = max(need.get(f'{c}|{m}', 0), a.mult * extra[c])
        else:
            chosen[conf] = pick

    if failed and not a.final:
        (out / 'need.json').write_text(json.dumps(need, indent=1))
        print('insufficient accepted candidates:')
        for conf, s in failed.items():
            for x in s:
                print(f'  {conf}: {x["cell"]} {x["mode"]}: {x["accepted"]} accepted, {x["needed"]} needed')
        print('wrote', out / 'need.json', '(generate another round)')
        sys.exit(3)
    (out / 'need.json').unlink(missing_ok=True)

    # ---- write configurations (never overwrite a different one: it may be trained already)
    fields = ['source_image', 'donor_image', 'patient_id', 'label', 'mask', 'cell', 'mode', 'cand_id', 'path',
              'hita', 'texture', 'contrast', 'coverage', 'vis_dice', 'ssim_s', 'ita_diff', 'resid']
    clash = []
    for conf, pick in chosen.items():
        d = out / conf / 'aug'
        dest = d / 'aug_list.csv'
        if dest.exists():
            old = [r['cand_id'] for r in csv.DictReader(open(dest, newline=''))]
            if old != [c['cand_id'] for c in pick]:
                clash.append(conf)
            continue
        d.mkdir(parents=True, exist_ok=True)
        with open(dest, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(pick)
    summ, dist = [], []
    for conf in CONFIGS:
        for cell, k in sorted(extra.items()):
            if k == 0:
                continue
            if conf in failed:
                summ.append({'config': conf, 'cell': cell, 'n': 0, 'status': 'FAILED: insufficient accepted candidates'})
                continue
            cs = [c for c in chosen[conf] if c['cell'] == cell]
            m = Counter(c['mode'] for c in cs)
            summ.append({'config': conf, 'cell': cell, 'n': len(cs),
                         **{x: m[x] for x in ('pig', 'tex', 'dis')},
                         **{f'{x}_share': round(m[x] / len(cs), 4) for x in ('pig', 'tex', 'dis')},
                         'status': 'ok' if conf not in clash else 'EXISTING LIST DIFFERS (kept old)'})
            g, y = cell.split('/')
            for d in DESC[y]:
                real = [v for v in (real_val(r, d) for r in refcell[cell]) if v is not None]
                rb = np.bincount([binof(g, d, v) for v in real], minlength=5)
                sb = np.bincount([binof(g, d, float(c[d])) for c in cs], minlength=5)
                for b in range(5):
                    dist.append({'config': conf, 'cell': cell, 'descriptor': d, 'bin': b + 1,
                                 'real': int(rb[b]), 'synthetic': int(sb[b]), 'combined': int(rb[b] + sb[b]),
                                 'real_share': round(rb[b] / rb.sum(), 4),
                                 'combined_share': round((rb[b] + sb[b]) / (rb.sum() + sb.sum()), 4),
                                 'reference_share': 0.2})
    with open(out / 'configs_summary.csv', 'w', newline='') as f:
        keys = ['config', 'cell', 'n', 'pig', 'tex', 'dis', 'pig_share', 'tex_share', 'dis_share', 'status']
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(summ)
    with open(out / 'distributions.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['config', 'cell', 'descriptor', 'bin', 'real', 'synthetic', 'combined',
                                          'real_share', 'combined_share', 'reference_share'])
        w.writeheader()
        w.writerows(dist)
    (out / 'configs.json').write_text(json.dumps(
        {'complete': [c for c in CONFIGS if c in chosen and c not in clash], 'failed': failed,
         'existing_list_differs': clash, 'extra': extra}, indent=1))

    # ---- report
    L = ['# Quality control and configurations', '', '## Thresholds (from no-swap reconstructions)', '',
         '| check | group | accept if | value | reference patches |', '|---|---|---|---:|---|']
    for k in spec:
        for g in ('light', 'dark'):
            t = thr[k][g]
            L.append(f'| {k} | {g} | {thr[k]["accept_if"]} p{thr[k]["percentile"]:g} | {t["value"]:.4f} | '
                     f'{t["n_ref"]} ({t["reference"]}) |')
    L += [f'| tone | light / dark | healthy-skin ITA > {CUT} / <= {CUT} | | |', '',
          '## Acceptance per swap type and cell', '',
          '| mode | cell | candidates | accepted | rate | ' + ' | '.join(f'rej. {r}' for r in reasons) + ' |',
          '|---|---|---:|---:|---:|' + '---:|' * len(reasons)]
    for r in acc_rows:
        L.append(f'| {r["mode"]} | {r["cell"]} | {r["n"]} | {r["accepted"]} | {r["rate"]:.3f} | '
                 + ' | '.join(str(r[f"rejected_{x}"]) for x in reasons) + ' |')
    L += ['', '## Acceptance by descriptor quintile (bins from training data; 1 = lowest)', '',
          '| cell | descriptor | quintile | candidates | acceptance |', '|---|---|---:|---:|---:|']
    L += [f'| {c} | {d} | {b} | {n} | {r:.3f} |' for c, d, b, n, r in strat]
    L += ['', '## Flags (possible disproportionate exclusion)', '']
    L += [f'- {x}' for x in flags] or ['- none']
    L += ['', '## Configurations', '', '| config | cell | n | pig | tex | dis | status |', '|---|---|---:|---:|---:|---:|---|']
    L += [f'| {s["config"]} | {s["cell"]} | {s["n"]} | {s.get("pig", "")} | {s.get("tex", "")} | {s.get("dis", "")} | '
          f'{s["status"]} |' for s in summ]
    (out / 'qc_report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib missing: no distribution figures')
        return
    (out / 'figures').mkdir(exist_ok=True)
    for conf in chosen:
        cells = [c for c in sorted(extra) if extra[c]]
        fig, axes = plt.subplots(len(cells), 4, figsize=(10, 2.2 * len(cells)), squeeze=False)
        for i, cell in enumerate(cells):
            for j, d in enumerate(DESC['1']):
                ax = axes[i][j]
                q = [r for r in dist if r['config'] == conf and r['cell'] == cell and r['descriptor'] == d]
                if not q:
                    ax.axis('off')
                    continue
                x = np.arange(1, 6)
                ax.bar(x - 0.2, [r['real_share'] for r in q], 0.38, color='#9e9e9e', label='real')
                ax.bar(x + 0.2, [r['combined_share'] for r in q], 0.38, color='#257de0', label='real + synthetic')
                ax.axhline(0.2, color='#333333', lw=0.8, ls='--')
                ax.set_title(f'{cell} {d}', fontsize=8)
                ax.set_xticks(x)
                ax.tick_params(labelsize=7)
        axes[0][0].legend(fontsize=7, frameon=False)
        fig.suptitle(f'{conf}: share per training quintile (dashed = reference 0.2)', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / 'figures' / f'distributions_{conf}.png', dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    main()
