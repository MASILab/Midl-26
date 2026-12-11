#!/usr/bin/env python3
"""Decide WHICH augmentations to make. Training split only. One plan per strategy
is shared by every generator (SCCI and the pigmentation-swap models), so all
methods get the same sources, the same cells and the same donor pools.

Skin-tone group of a patient: median ITA of the patient's healthy patches
(fallback: all patches; lesions lower ITA). ITA skin-colour categories of
Chardon et al. 1991 / Del Bino & Bernerd 2013: very light >55, light 41-55,
intermediate 28-41, tan 10-28, brown -30-10, dark <-30. Groups:
light = ITA > 28 (very light/light/intermediate, proxy for Fitzpatrick I-III),
dark = ITA <= 28 (tan/brown/dark, proxy for IV-VI). Same proxy as the report.

Budget: B = round(frac * n_train) synthetic patches (frac = 0.2 -> 848).

Strategies (donor = image whose skin colour the synthetic patch takes)
  random            B sources (the exact earlier 20% list in --source_list, else a
                    seeded random sample); donor pool = all training patches
  balanced          proposed. Spend B so the training set moves toward the
                    reweighing target of Kamiran & Calders (2012):
                        P*(g, y) = P(g) * P(y)
                    (tone independent of label, both marginals unchanged).
                    Synthetic patch for cell (g, y): a label-y source from the
                    OTHER tone group; donor pool = label-y patches of group g
  balanced_anylabel same cells and sources; donor pool = group g, any label
  balanced_anylabel_ptd
                    same cells and counts as balanced_anylabel, but each cell's patches
                    are split between one-factor swaps (column "mode"; models only, SCCI
                    cannot swap T or mu). Erythema cells: thirds pig/tex/dis; healthy
                    cells: halves pig/tex (a disease transplant always makes erythema):
                      pig  as balanced_anylabel: label-y source from the OTHER tone group,
                           pigmentation donor = group g, any label
                      tex  label-y source of group g (keeps its own P), texture donor =
                           group g, any label; label and mask = the source's
                      dis  healthy source of group g (its T, P) + disease code of an
                           erythema patch of any group; label 1, mask = that patch's mask
                    Every source at most once in the whole plan; a texture donor is
                    never the source itself.
  balanced_healthy_pt
                    as balanced_anylabel_ptd without disease swaps and with HEALTHY donors:
                    every cell halves pig/tex; pigmentation and texture donors = healthy
                    patches of group g.
  balanced_anylabel_pt
                    as balanced_healthy_pt (every cell halves pig/tex, no disease swaps) but
                    with balanced_anylabel_ptd's donors: P and T donors = group g, any label.
  balanced_anylabel_ptd_v2 / balanced_anylabel_pt_v2
                    v1 cut the light-lesion-on-dark-skin patches to 1/3 or 1/2 and retextured
                    real dark lesions. v2: every erythema-cell patch carries a lesion of the
                    OTHER tone group (as balanced's pigmentation swaps do); swaps only vary
                    the skin it lands on. P and T donors: group g, any label (both arms).
                    Erythema cells, thirds (ptd_v2) or halves (pt_v2):
                      pig     D(T_src, P_donor, mu_src)   other-group erythema source
                      pigtex  D(T_tdonor, P_donor, mu_src) same sources; T and P from two
                              different group-g donors (column
                              tex_donor_image); label and mask = the source's
                      dis     (ptd_v2 only) D(T_src, P_src, mu_donor): healthy group-g source
                              + mu of an erythema patch of the OTHER group; label 1, mask =
                              that patch's mask
                    Healthy cells, halves: pig / tex (tex: group-g source).
  random_ptd / random_healthy_pt
                    random's sources (--source_list) with the swap mix of
                    balanced_anylabel_ptd / balanced_healthy_pt. Rows split per source cell
                    (tone group, label): erythema rows thirds pig/tex/dis (ptd) or halves
                    pig/tex (pt); healthy rows halves pig/tex. P and T donors: any training
                    patch (ptd) or any healthy training patch (pt), any tone group. A dis row
                    replaces its listed erythema source by a random healthy patch of the same
                    tone group (not otherwise in the plan) + an erythema patch's mu; label 1,
                    mask = that patch's mask. So label and tone counts equal random's.
  dup_balanced      same cell counts; each synthetic patch duplicates a real patch
                    of that cell (sampling-only control); no generator
  disease_pig       disease-only: all B synthetic patches are erythema (label 1). Tone
                    split: the erythema patches move toward the training set's tone
                    shares, P*(g | y=1) = P(g) (the balanced target, within label 1).
                    Every row a pigmentation swap: erythema source from the OTHER tone
                    group; donor pool = erythema patches of group g (SCCI's plan)
  disease           same cells and counts, one third each (try9's plan; column "mode"):
                      pig  as disease_pig
                      tex  erythema source of group g, texture T from a healthy patch of
                           group g (a diseased donor's T would carry its own lesion)
                      dis  healthy source of group g (its T, P) + disease code of an
                           erythema patch of any group; label 1, mask = that patch's mask
                    B can exceed the erythema patches, so sources are reused: every
                    source once before any twice. A reused source's row gets pool
                    <pool>_r<pass> (same donors), so SCCI makes it in a separate run.

Donors are drawn uniformly at random from the row's pool. The models use the
donor written in each row; SCCI's direct sampler draws its own donor uniformly
from the same pool file (it cannot take a per-row donor). Same distribution,
different random draws.

Writes PLAN_DIR/plan.csv and PLAN_DIR/pools/<pool>.csv (column "name", unique).
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

CUT = 28.0


def patient_groups(rows):
    ita = defaultdict(lambda: ([], []))
    for r in rows:
        healthy, every = ita[r['patient_id']]
        every.append(float(r['ita']))
        if r['label'] == '0':
            healthy.append(float(r['ita']))
    return {p: 'light' if statistics.median(h or a) > CUT else 'dark'
            for p, (h, a) in ita.items()}


def allocate(counts, budget, target=None):
    """Extra patches per cell so the counts approach M * P(g) * P(y) (or M * target).

    Patches can only be added: cells already above target get 0. M is found by
    bisection so that the additions use the budget; rounding by largest remainder.
    """
    n = sum(counts.values())
    pg, py = defaultdict(float), defaultdict(float)
    for (g, y), c in counts.items():
        pg[g] += c / n
        py[y] += c / n
    target = target or {k: pg[k[0]] * py[k[1]] for k in counts}

    def extra(M):
        return {k: max(0.0, M * target[k] - counts[k]) for k in counts}

    lo, hi = 0.0, 10.0 * (n + budget)          # extra(lo) = 0 <= budget <= extra(hi)
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(extra(mid).values()) < budget:
            lo = mid
        else:
            hi = mid
    e = extra(hi)
    out = {k: int(np.floor(v)) for k, v in e.items()}
    rest = budget - sum(out.values())
    assert 0 <= rest <= len(out), rest
    for k in sorted(e, key=lambda k: e[k] - out[k], reverse=True)[:rest]:
        out[k] += 1
    assert sum(out.values()) == budget
    return out, target


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--strategy', required=True,
                    choices=['random', 'balanced', 'balanced_anylabel', 'balanced_anylabel_ptd',
                             'balanced_healthy_pt', 'balanced_anylabel_pt',
                             'balanced_anylabel_ptd_v2', 'balanced_anylabel_pt_v2',
                             'random_ptd', 'random_healthy_pt',
                             'dup_balanced', 'disease_pig', 'disease'])
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--source_list', help='random*: exact source list (CSV with "name")')
    ap.add_argument('--latent_names', help="SCCI latents/fnames.txt: donors are restricted to "
                    "images with an SCCI latent, for every method alike")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    (out / 'pools').mkdir(parents=True, exist_ok=True)

    train = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == 'train']
    group = patient_groups(train)
    for r in train:
        r['group'] = group[r['patient_id']]
    budget = round(a.frac * len(train))

    can_donate = lambda r: True
    if a.latent_names:
        lines = open(a.latent_names).read().splitlines()
        last_header = max(i for i, l in enumerate(lines) if l.startswith('#'))
        have = {l.split('.')[0] for l in lines[last_header + 1:] if l.strip()}
        can_donate = lambda r: r['image'].split('.')[0] in have
        print(f'SCCI latents: {len(have)}; training patches with a latent: '
              f'{sum(can_donate(r) for r in train)}/{len(train)}')

    pools = {}

    def pool(name, rows):
        rows = [r for r in rows if can_donate(r)]
        assert rows, f'empty donor pool {name}'
        pools[name] = rows
        return name

    cells = defaultdict(list)
    for r in train:
        cells[(r['group'], r['label'])].append(r)
    plan = []                                   # (source, donor or None, cell, pool)

    if a.strategy == 'random':
        if a.source_list:
            by_image = {r['image']: r for r in train}
            src = [by_image[r['name']] for r in csv.DictReader(open(a.source_list, newline=''))]
        else:
            src = [train[i] for i in rng.choice(len(train), budget, replace=False)]
        p = pool('all', train)
        for r in src:
            plan.append((r, pools[p][rng.integers(len(pools[p]))], f"{r['group']}/{r['label']}", p))
    elif a.strategy in ('random_ptd', 'random_healthy_pt'):
        with_dis = a.strategy == 'random_ptd'
        if a.source_list:                                      # the same sources as random
            by_image = {r['image']: r for r in train}
            src = [by_image[r['name']] for r in csv.DictReader(open(a.source_list, newline=''))]
        else:
            src = [train[i] for i in rng.choice(len(train), budget, replace=False)]
        donors = pool('all', train) if with_dis else pool('healthy', [r for r in train if r['label'] == '0'])
        sick = [r for r in train if r['label'] == '1' and r['mask']]
        listed = {r['image'] for r in src}
        by_cell = defaultdict(list)
        for r in src:
            by_cell[(r['group'], r['label'])].append(r)
        print('source cell  rows  (pig / tex / dis)')
        for (g, y), rows in sorted(by_cell.items()):
            modes = ('pig', 'tex', 'dis') if y == '1' and with_dis else ('pig', 'tex')
            k = len(rows)
            split = [k // len(modes) + (i < k % len(modes)) for i in range(len(modes))]
            print(f'{g:>5}/{y}    {k:4d}  ({" / ".join(map(str, split))})')
            order = [rows[i] for i in rng.permutation(k)]
            for mode, km in zip(modes, split):
                part, order = order[:km], order[km:]
                if mode == 'dis':                              # healthy source of tone group g
                    free = [r for r in cells[(g, '0')] if r['image'] not in listed]
                    assert km <= len(free), f'{g} dis: {km} needed, {len(free)} healthy sources'
                    part = [free[i] for i in rng.choice(len(free), km, replace=False)]
                    listed.update(r['image'] for r in part)
                    p = pool('erythema', sick)
                else:
                    p = donors
                for r in part:
                    d = pools[p][rng.integers(len(pools[p]))]
                    while d['image'] == r['image']:            # never its own donor
                        d = pools[p][rng.integers(len(pools[p]))]
                    plan.append((r, d, f'{g}/{"1" if mode == "dis" else y}', p, mode))
    elif a.strategy.startswith('disease'):
        counts = {k: len(v) for k, v in cells.items() if k[1] == '1'}
        share = {g: sum(len(v) for k, v in cells.items() if k[0] == g) / len(train) for g, _ in counts}
        extra, target = allocate(counts, budget, {k: share[k[0]] for k in counts})
        print('cell      real  target share   add')
        for k in sorted(counts):
            print(f'{k[0]:>5}/{k[1]}  {counts[k]:5d}        {target[k]:.4f}  {extra[k]:4d}')
        sick = [r for r in train if r['label'] == '1' and r['mask']]
        other = {'light': 'dark', 'dark': 'light'}
        for (g, _), k in sorted(extra.items()):
            modes = ('pig',) if a.strategy == 'disease_pig' else ('pig', 'tex', 'dis')
            for i, mode in enumerate(modes):
                km = k // len(modes) + (i < k % len(modes))
                if km == 0:
                    continue
                if mode == 'pig':            # (sources, donor pool)
                    src, p = [r for r in sick if r['group'] == other[g]], pool(f'{g}_1', cells[(g, '1')])
                elif mode == 'tex':
                    src, p = [r for r in sick if r['group'] == g], pool(f'{g}_0', cells[(g, '0')])
                else:
                    src, p = cells[(g, '0')], pool('erythema', sick)
                assert src, f'{g} {mode}: no sources'
                for j in range(km):          # every source once before any twice
                    if j % len(src) == 0:
                        perm = rng.permutation(len(src))
                    rp = p if j < len(src) else f'{p}_r{j // len(src) + 1}'
                    pools[rp] = pools[p]
                    plan.append((src[perm[j % len(src)]], pools[p][rng.integers(len(pools[p]))],
                                 f'{g}/1', rp, mode))
        for g in sorted(share):
            n = sum(counts.values())
            print(f'P({g} | y=1): before {counts[(g, "1")] / n:.3f}  '
                  f'after {(counts[(g, "1")] + extra[(g, "1")]) / (n + budget):.3f}  (P({g}) = {share[g]:.3f})')
    elif a.strategy in ('balanced_anylabel_ptd', 'balanced_healthy_pt', 'balanced_anylabel_pt'):
        with_dis = a.strategy == 'balanced_anylabel_ptd'
        any_donor = a.strategy != 'balanced_healthy_pt'
        counts = {k: len(v) for k, v in cells.items()}
        extra, target = allocate(counts, budget)              # = balanced_anylabel's cells
        print('cell      real  target share   add  (pig / tex / dis)')
        sick = [r for r in train if r['label'] == '1' and r['mask']]
        used = set()

        def take(rows, n, what):                             # sources: each at most once
            free = [r for r in rows if r['image'] not in used]
            assert n <= len(free), f'{what}: {n} needed, {len(free)} sources'
            picked = [free[i] for i in rng.choice(len(free), n, replace=False)]
            used.update(r['image'] for r in picked)
            return picked

        for (g, y), k in sorted(extra.items()):
            modes = ('pig', 'tex', 'dis') if y == '1' and with_dis else ('pig', 'tex')
            split = [k // len(modes) + (i < k % len(modes)) for i in range(len(modes))]
            print(f'{g:>5}/{y}  {counts[(g, y)]:5d}        {target[(g, y)]:.4f}  {k:4d}  '
                  f'({" / ".join(map(str, split))})')
            for mode, km in zip(modes, split):
                if km == 0:
                    continue
                donors = (pool(f'{g}_any', [r for r in train if r['group'] == g]) if any_donor
                          else pool(f'{g}_0', cells[(g, '0')]))           # P and T donors
                if mode == 'pig':
                    src, p = [r for r in train if r['label'] == y and r['group'] != g
                              and (y == '0' or r['mask'])], donors
                elif mode == 'tex':
                    src, p = [r for r in cells[(g, y)] if y == '0' or r['mask']], donors
                else:
                    src, p = cells[(g, '0')], pool('erythema', sick)
                for r in take(src, km, f'{g}/{y} {mode}'):
                    d = pools[p][rng.integers(len(pools[p]))]
                    while d['image'] == r['image']:                      # never its own donor
                        d = pools[p][rng.integers(len(pools[p]))]
                    plan.append((r, d, f'{g}/{y}', p, mode))
        for g in ('light', 'dark'):
            n0, n1 = counts[(g, '0')], counts[(g, '1')]
            e0, e1 = extra[(g, '0')], extra[(g, '1')]
            print(f'P(y=1 | {g}): before {n1 / (n0 + n1):.3f}  after {(n1 + e1) / (n0 + n1 + e0 + e1):.3f}')
    elif a.strategy in ('balanced_anylabel_ptd_v2', 'balanced_anylabel_pt_v2'):
        with_dis = a.strategy == 'balanced_anylabel_ptd_v2'
        counts = {k: len(v) for k, v in cells.items()}
        extra, target = allocate(counts, budget)              # = balanced_anylabel's cells
        sick = [r for r in train if r['label'] == '1' and r['mask']]
        used = set()

        def take(rows, n, what):                             # sources: each at most once
            free = [r for r in rows if r['image'] not in used]
            assert n <= len(free), f'{what}: {n} needed, {len(free)} sources'
            picked = [free[i] for i in rng.choice(len(free), n, replace=False)]
            used.update(r['image'] for r in picked)
            return picked

        def draw(p, avoid):                                  # uniform donor, not in avoid
            d = pools[p][rng.integers(len(pools[p]))]
            while d['image'] in avoid:
                d = pools[p][rng.integers(len(pools[p]))]
            return d

        print('cell      real  target share   add  (modes)')
        for (g, y), k in sorted(extra.items()):
            if y == '1':
                modes = ('pig', 'pigtex', 'dis') if with_dis else ('pig', 'pigtex')
            else:
                modes = ('pig', 'tex')
            split = [k // len(modes) + (i < k % len(modes)) for i in range(len(modes))]
            print(f'{g:>5}/{y}  {counts[(g, y)]:5d}        {target[(g, y)]:.4f}  {k:4d}  '
                  + ' / '.join(f'{m} {n}' for m, n in zip(modes, split)))
            pdon = tdon = pool(f'{g}_any', [r for r in train if r['group'] == g])   # P and T donors
            other = [r for r in train if r['label'] == y and r['group'] != g and (y == '0' or r['mask'])]
            for mode, km in zip(modes, split):
                if km == 0:
                    continue
                if mode in ('pig', 'pigtex'):
                    src = other
                elif mode == 'tex':
                    src = [r for r in cells[(g, y)] if y == '0' or r['mask']]
                else:
                    src = cells[(g, '0')]
                    mup = pool(f'erythema_{"light" if g == "dark" else "dark"}',
                               [r for r in sick if r['group'] != g])
                for r in take(src, km, f'{g}/{y} {mode}'):
                    if mode == 'pig':
                        plan.append((r, draw(pdon, {r['image']}), f'{g}/{y}', pdon, mode))
                    elif mode == 'tex':
                        plan.append((r, draw(tdon, {r['image']}), f'{g}/{y}', tdon, mode))
                    elif mode == 'pigtex':
                        d = draw(pdon, {r['image']})
                        plan.append((r, d, f'{g}/{y}', pdon, mode, draw(tdon, {r['image'], d['image']})))
                    else:
                        plan.append((r, draw(mup, {r['image']}), f'{g}/{y}', mup, mode))
        for g in ('light', 'dark'):
            n0, n1 = counts[(g, '0')], counts[(g, '1')]
            e0, e1 = extra[(g, '0')], extra[(g, '1')]
            print(f'P(y=1 | {g}): before {n1 / (n0 + n1):.3f}  after {(n1 + e1) / (n0 + n1 + e0 + e1):.3f}')
    else:
        counts = {k: len(v) for k, v in cells.items()}
        extra, target = allocate(counts, budget)
        print('cell      real  target share   add')
        for k in sorted(counts):
            print(f'{k[0]:>5}/{k[1]}  {counts[k]:5d}        {target[k]:.4f}  {extra[k]:4d}')
        for (g, y), k in sorted(extra.items()):
            if k == 0:
                continue
            if a.strategy == 'dup_balanced':
                for i in rng.choice(len(cells[(g, y)]), k, replace=True):
                    plan.append((cells[(g, y)][i], None, f'{g}/{y}', ''))
                continue
            other = [r for r in train if r['label'] == y and r['group'] != g
                     and (y == '0' or r['mask'])]
            if a.strategy == 'balanced':
                p = pool(f'{g}_{y}', cells[(g, y)])
            else:
                p = pool(f'{g}_any', [r for r in train if r['group'] == g])
            assert k <= len(other), f'cell {g}/{y}: {k} needed, {len(other)} sources'
            for i in rng.choice(len(other), k, replace=False):
                plan.append((other[i], pools[p][rng.integers(len(pools[p]))], f'{g}/{y}', p))
        for g in ('light', 'dark'):
            n0, n1 = counts[(g, '0')], counts[(g, '1')]
            e0, e1 = extra[(g, '0')], extra[(g, '1')]
            print(f'P(y=1 | {g}): before {n1 / (n0 + n1):.3f}  after {(n1 + e1) / (n0 + n1 + e0 + e1):.3f}')

    if a.strategy != 'dup_balanced':     # disease*: unique per pool (SCCI makes each pool in its own run)
        srcs = [(r['image'], p if a.strategy.startswith('disease') else '') for r, _, _, p, *_ in plan]
        assert len(srcs) == len(set(srcs)), 'a source appears twice (generators name outputs by source)'
    for name, rows in pools.items():
        with open(out / 'pools' / f'{name}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['name'])
            w.writerows([r['image']] for r in rows)
    has_td = any(len(x) > 5 for x in plan)          # pigtex rows: separate texture donor
    with open(out / 'plan.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source_image', 'donor_image', 'patient_id', 'label', 'mask', 'cell', 'pool',
                    'ita_source_meta', 'ita_donor_meta', 'mode'] + (['tex_donor_image'] if has_td else []))
        for r, d, cell, p, *m in plan:
            mode = m[0] if m else ''                 # '' = pigmentation swap (or duplicate)
            label, mask = ('1', d['mask']) if mode == 'dis' else (r['label'], r['mask'])
            w.writerow([r['image'], d['image'] if d else '', r['patient_id'], label, mask,
                        cell, p, r['ita'], d['ita'] if d else '', mode]
                       + ([m[1]['image'] if len(m) > 1 else ''] if has_td else []))
    print(f'{a.strategy}: {len(plan)} rows (budget {budget}), pools {sorted(pools)} -> {out}')


if __name__ == '__main__':
    main()
