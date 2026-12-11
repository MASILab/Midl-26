#!/usr/bin/env python3
"""Test whether spectral BioSkin can produce visible vascular change for ITA < -30.

Requires synthetic_erythema.py beside this script. No training-set balancing or
skin-tone-specific intervention strength is applied. This is a diagnostic.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw
from synthetic_erythema import (BioSkinSpectral, calculate_ita, intervene,
                                lesion_field, stable_token, source_key)

_MODEL = None
_CFG = None


def sources(root, hand_info, seed):
    manifest = root / 'XXXX-34'
    if manifest.is_file():
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            records = list(csv.DictReader(f))
        splits = {}
        for r in records:
            pid, split = r['patient_id'], r['split']
            if pid in splits and splits[pid] != split:
                raise ValueError('Patient split leakage in source metadata')
            splits[pid] = split
        result = [r for r in records if str(r['label']) == '0' and
                  (not r.get('skin_fraction') or float(r['skin_fraction']) == 1.0)]
    else:
        if not hand_info.is_file():
            raise FileNotFoundError(f'Missing HandInfo.csv: {hand_info}')
        with hand_info.open(newline='', encoding='utf-8-sig') as f:
            lookup = {Path(r['imageName']).stem.lower(): r for r in csv.DictReader(f)}
        result = []
        for p in (root / 'patches').glob('*.png'):
            parts = p.stem.rsplit('_', 2)
            if len(parts) != 3 or len(parts[1]) != 8 or not parts[2].isdigit():
                continue
            rec = lookup.get(parts[0].lower())
            if not rec:
                continue
            aspect = rec.get('aspectOfHand', '').lower()
            surface = 'dorsal' if 'dorsal' in aspect else 'palmar' if 'palmar' in aspect else None
            if not surface:
                continue
            pid = rec['id'].strip()
            result.append(dict(image=p.relative_to(root).as_posix(), patient_id=pid,
                               set_id=f'{pid}_{surface}', split='unspecified'))
        print('Using completed patch PNGs; final patient splits unavailable.', flush=True)
    return sorted(result, key=lambda r: stable_token(seed, source_key(r)))


def init_worker(cfg):
    global _MODEL, _CFG
    _CFG = cfg
    import torch
    torch.set_num_threads(cfg['threads_per_worker'])
    cv2.setNumThreads(1)
    _MODEL = BioSkinSpectral(SimpleNamespace(bioskin_dir=cfg['bioskin_dir'],
        model=cfg['model'], device='cpu', batch_size=cfg['batch_size']))


def worker(task):
    index, row = task
    cfg = _CFG
    path = Path(cfg['root']) / row['image']
    try:
        with Image.open(path) as im:
            if im.size != (256, 256):
                raise ValueError(f'Not a 256x256 patch: {im.size}')
        _, theta = _MODEL.encode_image(path)
        healthy = _MODEL.decode(theta)
        baseline = Path(cfg['out']) / 'healthy' / f'{index:05d}.png'
        healthy_bgr = _MODEL.save_rgb(healthy, baseline)
        ita_s, valid = calculate_ita(healthy_bgr, np.ones((256, 256), bool))
        if not valid:
            raise ValueError('ITA invalid')
        ita = float(ita_s)
        if ita >= cfg['ita_max']:
            baseline.unlink(missing_ok=True)
            return dict(status='not_dark', index=index, ita=ita)
        rng = np.random.default_rng(int(stable_token(cfg['seed'], source_key(row))[:16], 16))
        mode = str(rng.choice(['speckled', 'concentrated']))
        field, mask = lesion_field((256, 256), rng, mode, (0.2, 0.6))
        lab0 = cv2.cvtColor(healthy_bgr.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
        candidates = []
        best = None
        # Same intervention search distribution for all skin tones; no ITA-conditioned changes.
        for j in range(cfg['trials']):
            hb, o2 = (float(rng.uniform(0.5, 0.9)), float(rng.uniform(0.5, 0.9)))
            rec = dict(trial=j+1, hb_requested=hb, o2_requested=o2)
            try:
                edited, _, m = intervene(theta, field, _MODEL.indices, (hb, o2), _MODEL.hb_power)
                changed = _MODEL.decode(edited)
                dest = Path(cfg['out']) / 'scratch' / f'{index:05d}_{j:02d}.png'
                changed_bgr = _MODEL.save_rgb(changed, dest)
                diff = changed_bgr.astype(np.float32) - healthy_bgr.astype(np.float32)
                dlab = cv2.cvtColor(changed_bgr.astype(np.float32)/255, cv2.COLOR_BGR2LAB) - lab0
                da = float(dlab[..., 1][mask].mean())
                mae = float(np.abs(diff)[mask].mean())
                de = float(np.linalg.norm(dlab, axis=2)[mask].mean())
                passed = int(da >= 1.0 and mae >= 1.0)
                rec.update(status='ok', delta_a=da, rgb_mae=mae, delta_e76=de,
                           heuristic_pass=passed,
                           hb_realized=m['hb_physical_mean_change_inside'],
                           o2_realized=m['o2_physical_mean_change_inside'],
                           hb_limited=m['hb_headroom_limited_fraction'],
                           o2_limited=m['o2_headroom_limited_fraction'])
                # Prefer passing candidates; within that choose largest measured color difference.
                score = (passed, de)
                if best is None or score > best[0]:
                    best = (score, j, changed_bgr.copy())
                dest.unlink(missing_ok=True)
            except (AssertionError, ValueError, RuntimeError) as exc:
                rec.update(status=f'{type(exc).__name__}: {str(exc)[:120]}', heuristic_pass=0)
            candidates.append(rec)
        best_trial = None
        if best is not None:
            best_trial = best[1] + 1
            # cv2 writes uint8 BGR directly; avoids applying BioSkin's gamma transform twice.
            cv2.imwrite(str(Path(cfg['out']) / 'best' / f'{index:05d}.png'), best[2])
            if cfg['gallery_count'] > 0:
                canvas = Image.new('RGB', (256*3, 288), 'white')
                with Image.open(baseline) as im:
                    canvas.paste(im.convert('RGB'), (0, 32))
                canvas.paste(Image.fromarray(cv2.cvtColor(best[2], cv2.COLOR_BGR2RGB)), (256, 32))
                canvas.paste(Image.fromarray(mask.astype(np.uint8)*255).convert('RGB'), (512, 32))
                d = ImageDraw.Draw(canvas)
                for k, name in enumerate(('BioSkin healthy', 'Best candidate', 'Lesion mask')):
                    d.text((k*256+5, 8), name, fill='black')
                canvas.save(Path(cfg['out']) / 'galleries' / f'{index:05d}.png')
        return dict(status='dark', index=index, ita=ita, row=row, mode=mode,
                    best_trial=best_trial, candidates=candidates,
                    any_pass=any(c.get('heuristic_pass') for c in candidates))
    except Exception as exc:
        return dict(status='failed', index=index, error=f'{type(exc).__name__}: {exc}')


def write_csv(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--hand-info', type=Path, default=Path('/workspace/dataset/Hands/HandInfo.csv'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bioskin-dir', type=Path, required=True)
    p.add_argument('--model', type=Path)
    p.add_argument('--n', type=int, default=50, help='Target number of dark-ITA patches')
    p.add_argument('--ita-max', type=float, default=-30.0)
    p.add_argument('--trials', type=int, default=12)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--threads-per-worker', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=60000)
    p.add_argument('--gallery-count', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.n, a.trials, a.workers, a.threads_per_worker, a.batch_size) < 1:
        p.error('n, trials, workers, threads, and batch-size must be positive')
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        p.error('--out must be new or empty')
    model = a.model or a.bioskin_dir / 'pretrained_models' / 'BioSkin'
    for suffix in ('.json', '.pt'):
        if not Path(str(model) + suffix).is_file():
            p.error(f'Missing checkpoint {model}{suffix}')
    rows = sources(a.data_root.resolve(), a.hand_info, a.seed)
    if not rows:
        p.error('No source patches available')
    for d in ('healthy', 'best', 'galleries', 'scratch'):
        (out / d).mkdir(parents=True, exist_ok=True)
    cfg = dict(root=str(a.data_root.resolve()), out=str(out),
               bioskin_dir=str(a.bioskin_dir.resolve()), model=str(model.resolve()),
               batch_size=a.batch_size, threads_per_worker=a.threads_per_worker,
               seed=a.seed, ita_max=a.ita_max, trials=a.trials,
               gallery_count=a.gallery_count)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2, default=str))
    pending = {}
    submitted = examined = selected = failures = 0
    patch_rows, trial_rows = [], []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn'),
                             initializer=init_worker, initargs=(cfg,)) as pool:
        while submitted < len(rows) and len(pending) < a.workers:
            pending[pool.submit(worker, (submitted+1, rows[submitted]))] = True
            submitted += 1
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future)
                result = future.result()
                examined += 1
                if result['status'] == 'failed':
                    failures += 1
                    print('FAILED', result['index'], result['error'], flush=True)
                elif result['status'] == 'dark':
                    selected += 1
                    if selected <= a.n:
                        r = result['row']
                        patch_rows.append(dict(source_image=r['image'], patient_id=r['patient_id'],
                                               set_id=r.get('set_id',''), split=r.get('split',''),
                                               healthy_ita=result['ita'], mode=result['mode'],
                                               any_heuristic_pass=int(result['any_pass']),
                                               best_trial=result['best_trial'],
                                               best_image_index=result['index'],
                                               successful_trials=sum(x['status']=='ok' for x in result['candidates'])))
                        for trial in result['candidates']:
                            trial_rows.append(dict(source_image=r['image'], patient_id=r['patient_id'],
                                                   healthy_ita=result['ita'], **trial))
                    else:
                        for d in ('healthy', 'best', 'galleries'):
                            (out/d/f"{result['index']:05d}.png").unlink(missing_ok=True)
                if examined % 10 == 0:
                    print(f'Examined {examined}; qualifying {min(selected,a.n)}/{a.n}; failed {failures}', flush=True)
            write_csv(out / 'per_patch.csv', patch_rows)
            write_csv(out / 'per_trial.csv', trial_rows)
            if selected >= a.n:
                for f in pending:
                    f.cancel()
                break
            while submitted < len(rows) and len(pending) < a.workers:
                pending[pool.submit(worker, (submitted+1, rows[submitted]))] = True
                submitted += 1
    # Keep only the requested number of galleries (selected patches, not source indices).
    keep = {int(r['best_image_index']) for r in patch_rows[:a.gallery_count] if r.get('best_image_index')}
    for gallery in sorted((out/'galleries').glob('*.png')):
        if int(gallery.stem) not in keep:
            gallery.unlink()
    successes = sum(r['any_heuristic_pass'] for r in patch_rows)
    summary = dict(examined=examined, dark_patches=len(patch_rows), target=a.n,
                   with_any_heuristic_pass=successes,
                   fraction_with_any_heuristic_pass=successes/len(patch_rows) if patch_rows else None,
                   failed=failures, trials_per_patch=a.trials,
                   caveat='Heuristic pass does not establish human visibility.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
