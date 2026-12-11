"""Pick the training config whose disease code is best separated from healthy skin
(texture and tone), and write the hands training command for it.

INPUT: a factor_swaps.py output folder (--swaps). Every run in it was scored on the SAME
swap pairs and the same lesion images (pairs are sampled once, from its first --run), so
runs are compared pair by pair: <swaps>/<run>/pairs_{pig,texture,disease}.csv and
<run>/removal.csv.

DISEASE LEAK INDEX (lower is better, 0 ideal): the mean of five terms, each 0 to 1.
  dis_tone  disease swap: pigmentation follow on skin outside every lesion.
  dis_tex   disease swap: texture follow on skin outside every lesion.
  rem_tone  removing the disease (base vs reconstruction, same lesion image): tone shift
            outside the lesion, deg ITA, divided by the reference run's mean ITA gap
            between swap recipients and donors (a typical patient-to-patient tone gap).
  rem_tex   removing the disease: 1 - SSIM structure outside the lesion.
  dis_ctrl  disease swap: share of the soft lesion Dice lost when the disease code comes
            from the donor, max(0, no swap - swap) / no swap. The lesion should follow
            the disease code, not the recipient's skin.
  The first four are the disease pathway changing healthy skin; the fifth is the lesion
  being decided by the skin codes instead of the disease code.

GUARDS against --reference (point estimates, --margin): the other two factors must keep
working and stay apart, and plain lesion localisation must hold.
  pigmentation swap, pigmentation follow   >= reference - margin
  texture swap, texture follow             >= reference - margin
  pigmentation swap, texture follow        <= reference + margin
  texture swap, pigmentation follow        <= reference + margin
  no-swap soft lesion Dice                 >= reference - margin
  with --psnr_margin: test PSNR            >= best candidate's PSNR - psnr_margin (dB)

CHOICE among the --candidate runs that pass the guards:
  1. best = the lowest index;
  2. tied = every passing candidate whose index is not credibly worse than the best: the
     95% CI of (candidate - best) reaches 0 (patient bootstrap, paired: the same
     resampled patients for every run);
  3. chosen = the simplest tied config: fewest extra mechanisms (dense/pooled dcon,
     mask gradient into Z_d, gate trained only by mask losses, recon gradient into Z_d),
     then the lowest index. With few test patients, a gain that is within noise does not
     buy extra machinery.
Runs in --swaps that are not candidates (e.g. try9) are shown for context only.

OUTPUT (--out): selection.txt (report), selection.csv (one row per run), hands_run.json
(the hands run's name, --out and log), and
hands_command.sh: the chosen run's training args exactly as its config.json recorded
them, with --data_root/--out set for hands, no unlabeled set, --epochs --hands_epochs,
--upsample resize and --resume.
"""
import argparse
import csv
import json
import re
import shlex
from datetime import date
from pathlib import Path

import numpy as np

SWAPS = ('pig', 'texture', 'disease')
TERMS = ('dis_tone', 'dis_tex', 'rem_tone', 'rem_tex', 'dis_ctrl')
TERM_NAME = {'dis_tone': 'disease swap, tone follow', 'dis_tex': 'disease swap, texture follow',
             'rem_tone': 'removal, tone shift / ITA gap', 'rem_tex': 'removal, 1 - SSIM structure',
             'dis_ctrl': 'disease swap, lesion Dice lost'}
# (label, table, column, which way is better)
GUARDS = [('pigmentation swap, pigmentation follow', 'pig', 'F_pig', 'higher'),
          ('texture swap, texture follow', 'texture', 'F_tex', 'higher'),
          ('pigmentation swap, texture follow', 'pig', 'F_tex', 'lower'),
          ('texture swap, pigmentation follow', 'texture', 'F_pig', 'lower'),
          ('no-swap soft lesion Dice', 'removal', 'noswap_soft_dice', 'higher')]
UNLABELED_ARGS = ('unlabeled_root', 'w_unsup', 'unsup_ramp', 'unlab_ratio', 'unlab_min_skin')
REPO = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------- loading
def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load_run(swaps, name):
    run = {}
    for sw in SWAPS:
        rows = read_csv(swaps / name / f'pairs_{sw}.csv')
        run[sw] = {'key': [(r['recipient'], r['donor']) for r in rows],
                   'patient': [r['recipient_patient'] for r in rows],
                   **{c: np.array([as_float(r[c]) for r in rows])
                      for c in rows[0] if c not in ('recipient', 'donor', 'recipient_label',
                                                    'donor_label', 'recipient_patient')}}
    rows = read_csv(swaps / name / 'removal.csv')
    run['removal'] = {'key': [r['image'] for r in rows], 'patient': [r['patient'] for r in rows],
                      **{c: np.array([as_float(r[c]) for r in rows])
                         for c in rows[0] if c not in ('image', 'patient')}}
    return run


# ------------------------------------------------------------------------- statistics
def wmean(x, pidx, W):
    """Patient-weighted mean of x, one value per row of W (B, n_patients)."""
    w = W[:, pidx]
    ok = np.isfinite(x)
    num = (w[:, ok] * x[ok]).sum(1)
    den = w[:, ok].sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def terms_of(run, P, W, ita_scale):
    d, rem = run['disease'], run['removal']
    both = np.isfinite(d['dice']) & np.isfinite(d['dice_ref'])
    ref = wmean(np.where(both, d['dice_ref'], np.nan), P['disease'], W)
    swp = wmean(np.where(both, d['dice'], np.nan), P['disease'], W)
    with np.errstate(invalid='ignore', divide='ignore'):
        ctrl = np.clip((ref - swp) / ref, 0, None)
    t = {'dis_tone': wmean(d['F_pig'], P['disease'], W),
         'dis_tex': wmean(d['F_tex'], P['disease'], W),
         'rem_tone': wmean(rem['removal_ita_shift'], P['removal'], W) / ita_scale,
         'rem_tex': 1 - wmean(rem['removal_ssim_s'], P['removal'], W),
         'dis_ctrl': ctrl}
    t['index'] = np.mean([t[k] for k in TERMS], axis=0)
    return t


def guard_values(run, P, W):
    return {g: wmean(run[tab][col], P[tab], W)[0] for g, tab, col, _ in GUARDS}


def ci(v, level):
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    a = (100 - level) / 2
    return np.percentile(v, a), np.percentile(v, 100 - a)


# ------------------------------------------------------------------------ the configs
def extras(cfg):
    out = []
    if float(cfg.get('w_dcon', 0) or 0) > 0:
        out.append(f"dcon {cfg.get('dcon_target', '?')}")
    if float(cfg.get('zd_gate_grad', 0) or 0) > 0:
        out.append('mask gradient into Z_d')
    if float(cfg.get('gate_recon_grad', 1.0)) < 1:
        out.append('gate from mask losses only')
    if cfg.get('no_detach_mu'):
        out.append('recon gradient into Z_d')
    return out


def train_options(script):
    """{option: is_store_true} for every --option train.py defines (read from its source,
    so the training environment's imports are not needed here)."""
    src = Path(script).read_text()
    calls = re.split(r'add_argument\(', src)[1:]
    opts = {}
    for c in calls:
        m = re.match(r"\s*'--([A-Za-z0-9_]+)'", c)
        if m:
            opts[m.group(1)] = 'store_true' in c[:400]
    return opts


def hands_command(cfg, a, chosen, train_dir, reason):
    opts = train_options(a.train_script)
    args = {k: v for k, v in cfg.items() if k in opts and k not in UNLABELED_ARGS}
    stem = Path(train_dir).name
    name = 'hands_' + stem + ('' if 'resize' in stem else '_resize')
    args.update(data_root=str(a.hands_data), out=str(Path(a.hands_out_root) / name),
                epochs=a.hands_epochs, upsample='resize', resume=True)
    order = ['data_root', 'out'] + [k for k in args if k not in ('data_root', 'out')]
    parts = []
    for k in order:
        v = args[k]
        if opts[k]:
            if v:
                parts.append(f'--{k}')
            continue
        if v is None or v == '':
            continue
        if isinstance(v, (list, tuple)):
            parts.append(f'--{k} ' + ' '.join(shlex.quote(str(x)) for x in v))
        else:
            parts.append(f'--{k} {shlex.quote(str(v))}')
    log = Path(a.log_dir) / f'{name}.txt'
    train_root = Path(a.train_script).resolve().parent
    body = ' \\\n    '.join(parts)
    changed = [f'--{k}' for k in ('upsample',) if cfg.get(k) not in ('resize',)]
    lines = [
        '#!/usr/bin/env bash',
        f'# Written by select_config.py on {date.today()}: hands run with the config of',
        f'# {chosen} ({train_dir}).',
        f'# Why: {reason}',
        '# Args = its config.json, except --data_root/--out (hands), --epochs, --resume, no',
        '# unlabeled set (hands has none)' + (', and --upsample resize (it was trained '
                                              'with the old deconv decoder).'
                                              if changed else '.'),
        'set -euo pipefail',
        f'cd {shlex.quote(str(train_root))}',
        f'mkdir -p {shlex.quote(str(log.parent))}',
        f'CUDA_VISIBLE_DEVICES={a.gpu} {a.python} train.py \\\n    {body} \\\n'
        f'    > {shlex.quote(str(log))} 2>&1',
        '']
    return '\n'.join(lines), name, log


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--swaps', type=Path, required=True, help='factor_swaps.py --out folder')
    ap.add_argument('--reference', required=True,
                    help='run name in --swaps the guards compare against (the incumbent)')
    ap.add_argument('--candidate', action='append', required=True, metavar='NAME=TRAIN_OUT',
                    help='a run that may be chosen: its name in --swaps and its training '
                         '--out folder (config.json, metrics.json). Repeat.')
    ap.add_argument('--out', type=Path, default=None, help='default: <swaps>/selection')
    ap.add_argument('--margin', type=float, default=0.05)
    ap.add_argument('--psnr_margin', type=float, default=None,
                    help='reconstruction guard (off by default): a candidate fails if its test '
                         'PSNR (metrics.json, best_auroc checkpoint) is more than this many dB '
                         'below the best candidate\'s')
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--ci', type=float, default=95)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hands_data', default='/XXXX-31/XXXX-11/XXXX-1/workspace/dataset/hands_fake_disease')
    ap.add_argument('--hands_out_root', default='/XXXX-31/XXXX-11/XXXX-1/workspace-2/experiments/try10')
    ap.add_argument('--hands_epochs', type=int, default=250)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--python', default='python')
    ap.add_argument('--train_script', default=str(REPO / 'try10' / 'train.py'))
    ap.add_argument('--log_dir', default=str(REPO / 'try10' / 'hands'))
    a = ap.parse_args()
    out = a.out or a.swaps / 'selection'
    out.mkdir(parents=True, exist_ok=True)

    cands = dict(c.split('=', 1) for c in a.candidate)
    names = [r['run'] for r in read_csv(a.swaps / 'summary.csv')]
    for n in [a.reference, *cands]:
        if n not in names:
            raise SystemExit(f'{n} is not in {a.swaps / "summary.csv"} (runs: {names})')
    runs = {n: load_run(a.swaps, n) for n in names}
    ref = runs[a.reference]
    for n, r in runs.items():                       # paired comparison needs the same pairs
        for tab in (*SWAPS, 'removal'):
            if r[tab]['key'] != ref[tab]['key']:
                raise SystemExit(f'{n}: {tab} pairs differ from {a.reference}; runs must come '
                                 'from one factor_swaps.py call')
    patients = sorted({p for tab in (*SWAPS, 'removal') for p in ref[tab]['patient']})
    pid = {p: i for i, p in enumerate(patients)}
    P = {tab: np.array([pid[p] for p in ref[tab]['patient']]) for tab in (*SWAPS, 'removal')}
    ita_scale = float(np.nanmean(ref['pig']['ita_gap_before']))

    one = np.ones((1, len(patients)))
    rng = np.random.default_rng(a.seed)
    W = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=a.n_boot)
    point = {n: {k: v[0] for k, v in terms_of(r, P, one, ita_scale).items()} for n, r in runs.items()}
    boot = {n: terms_of(r, P, W, ita_scale)['index'] for n, r in runs.items()}
    guards = {n: guard_values(r, P, one) for n, r in runs.items()}

    cfgs, metrics = {}, {}
    for n, d in cands.items():
        cpath = Path(d) / 'config.json'
        if not cpath.exists():
            raise SystemExit(f'{n}: no {cpath} (the training --out folder)')
        cfgs[n] = json.loads(cpath.read_text())
        mpath = Path(d) / 'metrics.json'
        metrics[n] = json.loads(mpath.read_text()) if mpath.exists() else None

    fails = {}
    for n in cands:
        f = []
        for g, _, _, better in GUARDS:
            v, r0 = guards[n][g], guards[a.reference][g]
            bad = v < r0 - a.margin if better == 'higher' else v > r0 + a.margin
            if bad:
                f.append(f'{g} {v:.2f} vs {r0:.2f}')
        fails[n] = f
    if a.psnr_margin is not None:                   # reconstruction guard, among candidates
        psnr = {n: (((metrics[n] or {}).get('at_best_auroc') or {}).get('test') or {}).get('psnr')
                for n in cands}
        top = max((float(v) for v in psnr.values() if v is not None), default=None)
        for n in cands:
            if psnr[n] is None:
                fails[n].append('no test PSNR in metrics.json')
            elif float(psnr[n]) < top - a.psnr_margin:
                fails[n].append(f'test PSNR {float(psnr[n]):.1f} vs best {top:.1f} '
                                f'(> {a.psnr_margin:g} dB lower)')
    passing = [n for n in cands if not fails[n]]
    if not passing:
        raise SystemExit('no candidate passes the guards: ' + json.dumps(fails, indent=1))

    best = min(passing, key=lambda n: point[n]['index'])
    diff_best = {n: ci(boot[n] - boot[best], a.ci) for n in passing}
    tied = [n for n in passing if n == best or diff_best[n][0] <= 0]
    chosen = min(tied, key=lambda n: (len(extras(cfgs[n])), point[n]['index']))
    stack = np.stack([boot[n] for n in passing])
    ok = np.isfinite(stack).all(0)
    win = np.argmin(stack[:, ok], axis=0)
    p_best = {n: float((win == i).mean()) for i, n in enumerate(passing)}

    if chosen == best:
        reason = (f'lowest disease leak index ({point[best]["index"]:.3f}) among the runs that '
                  'pass the guards' + ('' if len(tied) == 1 else
                                       f'; tied with {", ".join(t for t in tied if t != best)} '
                                       'but it is also the simplest'))
    else:
        lo, hi = diff_best[chosen]
        reason = (f'{best} has the lowest index ({point[best]["index"]:.3f}) but {chosen} '
                  f'({point[chosen]["index"]:.3f}) is not credibly worse (difference '
                  f'{point[chosen]["index"] - point[best]["index"]:+.3f}, {a.ci:.0f}% CI '
                  f'[{lo:+.3f}, {hi:+.3f}]) and uses fewer extra mechanisms')

    # ---------------------------------------------------------------- report
    L = ['DISEASE DISENTANGLEMENT: CONFIG SELECTION', '=' * 41,
         f'Swaps: {a.swaps}   reference (guards): {a.reference}   candidates: '
         f'{", ".join(cands)}',
         f'{len(patients)} test patients; {a.ci:.0f}% CIs from {a.n_boot} paired patient '
         f'bootstrap resamples. rem_tone divides by {ita_scale:.1f} deg ITA (the reference\'s '
         'mean recipient-donor gap).', '',
         'Disease leak index (lower = better, 0 ideal) and its five terms:']
    w = max(len(n) for n in names) + 2
    L.append(f'  {"run":{w}s}{"index [CI]":>24s}' + ''.join(f'{t:>10s}' for t in TERMS)
             + '   d vs ref [CI]')
    for n in names:
        lo, hi = ci(boot[n], a.ci)
        dl, dh = ci(boot[n] - boot[a.reference], a.ci)
        tag = '' if n in cands else '   (context only)'
        L.append(f'  {n:{w}s}{point[n]["index"]:>8.3f} [{lo:.3f}, {hi:.3f}]  '
                 + ''.join(f'{point[n][t]:>10.3f}' for t in TERMS)
                 + ('' if n == a.reference else
                    f'   {point[n]["index"] - point[a.reference]["index"]:+.3f} '
                    f'[{dl:+.3f}, {dh:+.3f}]') + tag)
    L += ['  ' + ', '.join(f'{t} = {TERM_NAME[t]}' for t in TERMS), '',
          f'Guards (point estimates; margin {a.margin}):',
          f'  {"run":{w}s}' + ''.join(f'{g[:26]:>28s}' for g, *_ in GUARDS)]
    for n in names:
        L.append(f'  {n:{w}s}' + ''.join(f'{guards[n][g]:>28.3f}' for g, *_ in GUARDS)
                 + ('' if n not in cands else ('   pass' if not fails[n] else
                                               '   FAIL: ' + '; '.join(fails[n]))))
    L += ['', 'Candidates:']
    for n in cands:
        ex = extras(cfgs[n])
        line = (f'  {n:{w}s}extras: {", ".join(ex) if ex else "none"};  upsample '
                f'{cfgs[n].get("upsample") or "deconv"}')
        if n in passing:
            line += f';  P(lowest index) {p_best[n]:.2f}'
        L.append(line)
        m = metrics[n] and metrics[n].get('at_best_auroc', {})
        if m:
            t, z = m.get('test') or {}, m.get('zd_intervention_val') or {}
            g = lambda d, k, nd=2: (f'{float(d[k]):.{nd}f}' if d.get(k) is not None else 'n/a')
            L.append(f'  {"":{w}s}test (metrics.json, best_auroc): gate mean on healthy '
                     f'{g(t, "gate_mean_healthy")}, localization ratio '
                     f'{g(t, "localization_ratio")}, PSNR {g(t, "psnr", 1)} (base on healthy '
                     f'{g(t, "base_psnr_healthy", 1)}), disease AUROC {g(t, "disease_auroc", 3)}; '
                     f'lesion change with real z {g(z, "change_real", 3)} vs shuffled z '
                     f'{g(z, "change_zd_shuffled", 3)}')
    L += ['', f'Lowest index among passing candidates: {best}',
          f'Tied with it (CI of the difference reaches 0): {", ".join(tied)}',
          f'CHOSEN for hands: {chosen}', f'  {reason}']

    script, hname, log = hands_command(cfgs[chosen], a, chosen, cands[chosen], reason)
    (out / 'hands_command.sh').write_text(script)
    (out / 'hands_run.json').write_text(json.dumps(
        {'chosen': chosen, 'name': hname, 'out': str(Path(a.hands_out_root) / hname),
         'log': str(log)}, indent=2))
    L += ['', f'Wrote {out / "hands_command.sh"} (run: {hname}; log: {log}):', '', script]
    (out / 'selection.txt').write_text('\n'.join(L) + '\n')
    with open(out / 'selection.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['run', 'candidate', 'chosen', 'index', 'index_ci_lo', 'index_ci_hi',
                     *TERMS, *[g for g, *_ in GUARDS], 'guards', 'extras'])
        for n in names:
            lo, hi = ci(boot[n], a.ci)
            wr.writerow([n, n in cands, n == chosen, point[n]['index'], lo, hi,
                         *[point[n][t] for t in TERMS], *[guards[n][g] for g, *_ in GUARDS],
                         ('pass' if not fails.get(n) else '; '.join(fails[n])) if n in cands else '',
                         '; '.join(extras(cfgs[n])) if n in cands else ''])
    print('\n'.join(L))


if __name__ == '__main__':
    main()
