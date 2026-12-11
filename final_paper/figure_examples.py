#!/usr/bin/env python3
"""Example images for the paper's problem / method figures, all as standalone PNGs.

  python final_paper/figure_examples.py                         # all three parts
  python final_paper/figure_examples.py --parts resnet swaps    # a subset

Every image is its own PNG (no titles or axes), at --scale x the patch size, with an
optional thin outline of the lesion mask. Every part also writes a CSV listing what it
picked and why, so the choice can be checked. Picks are random among qualifying
patches (--seed), not the most flattering ones.

1. resnet  GVHD patches of --resnet_splits (default test; val adds
           OUT_AUG/<--arm>/resnet/val_predictions.csv), no-aug ResNet.
           Skin type at patient level: median ITA of the patient's healthy patches IN THAT
           SPLIT, binned as breakdown.py does (I-III = ITA > 28; V = -30..10, VI < -30).
           Val caveat: train_resnet.py picks the checkpoint and fits Platt scaling on val, so
           val predictions are not held out the way test ones are.
             resnet/light_success_*.png  erythema patch, FST I-III patient, predicted erythema
             resnet/dark_fail_*.png      erythema patch, FST in --dark_fst (default IV-VI),
                                         predicted healthy
           pred_label from the CSV = the ResNet's own threshold. Only patches whose lesion
           covers --lesion_frac of the patch (so the outline means something).
2. cgddi   Hands (fake disease on healthy hands, pixel-aligned clean reference). cgDDI's
           pseudo-healthy output vs the clean reference, inside the lesion mask:
           GMSD (structure, Xue et al. 2014), L1, and mean CIEDE2000 dE (colour).
           Candidates: lesion fraction in --cgddi_frac (default 0.2-0.6) and dE at or
           above the --min_de_pct percentile of the candidates (colour clearly off);
           among those, the lowest GMSD (structure kept). At most --per_patient per patient.
             cgddi/NN_<id>_input.png, _cgddi.png, _reference.png
3. swaps   try9 soft_dice_rmmd on the part-1 dark-skin failures (sources). For each
           source, --k donors per factor, from the GVHD TRAIN split:
             pig  D(T_src, P_donor, mu_src)  donors = healthy train patches, one drawn
                  at random from each of k equal ITA-quantile bands (light -> dark)
             tex  D(T_donor, P_src, mu_src)  donors = random healthy train patches
             dis  D(T_src, P_src, mu_donor)  donors = random erythema train patches;
                  outline = the DONOR's mask (where the new lesion is)
             removal  D(T_src, P_src, mu_healthy)  disease code of a random healthy train
                  patch (dis_removed.png; outline = the source lesion it should remove)
           grid.png: solid cyan = lesion in that image (donor's for disease swaps), dashed
           yellow = the source lesion, to see what a disease swap retains.
           The same factor swaps as aug_pipeline/generate.py.
             swaps/src_NN/source.png, pseudo_healthy.png, pig_J.png, tex_J.png,
             dis_J.png, dis_removed.png, grid.png (viewing aid: one row per factor), donors.csv

4. cgddi_gvhd  cgDDI (Kandinsky 2.2 inpainting) on the part-1 GVHD patches, the lesion
           replaced with healthy skin. Settings copied from inpaint/kadinsky_whole_hand.py
           (the hands cgDDI run): model, fp16 + CPU offload, negative prompt, mask blur 6,
           seed 42 on a CPU generator, 50 steps. Two differences, both chosen for GVHD:
             input   a 512x512 window of the SOURCE PHOTO at native resolution around the
                     patch (Kandinsky's working size, so nothing is resized), masked only
                     inside the patch's own lesion mask; the patch is cropped back out
             prompt  'A photograph of healthy, smooth, normal human skin on the <body_region>
                     of a patient with chronic graft-versus-host disease.'
           MAPPING CHECK FIRST, nothing assumed: the 256x256 crop of source_photo at
           (patch_x, patch_y) must reproduce the saved patch (mean |diff| <= --map_tol grey
           levels, JPEG-decoder rounding), and offset (0, 0) must fit better than every
           shift up to 2 px. Raw and EXIF-rotated photos are both tried. A patch that fails
           is refused (not inpainted); if none passes, the part refuses outright.
           --map_check_only runs only the check (no diffusers needed).
           Colour report per patch (no healthy ground truth on GVHD): CIEDE2000 between the
           mean colour of the inpainted lesion and of the patch's own non-lesion skin, the
           ITA of both, and mean per-pixel dE outside the lesion (change where nothing
           should change).
             cgddi_gvhd/<set>_NN_input.png, _cgddi.png (lesion outlined), _window_input.png,
             _window_cgddi.png (512 context, patch boxed), mapping_check.csv, picked.csv

Run on XXXX-9 (needs torch + matplotlib, e.g. source XXXX-27/XXXX-1/XXXX-30/bin/activate).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'aug_pipeline'))
sys.path.insert(0, str(REPO / 'inference' / 'analysis'))
from breakdown import fitz, group              # noqa: E402
from generate import load, load_model          # noqa: E402
import metric_kernels as mk                    # noqa: E402

W = '/XXXX-31/XXXX-11/XXXX-1/workspace-2'
ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
IT = f'{W}/inpaint_test_info'


# recorded pre-move paths -> where they live now (hands_inpainting.sh's --path_map first,
# then compare_runs.py's PATH_MAP)
PATH_MAP = [('/workspace-global', IT), ('/workspace-global', '/XXXX-31/XXXX-11/XXXX-1/workspace-global'),
            ('/workspace-2', W), ('/workspace', '/XXXX-31/XXXX-11/XXXX-1/workspace')]


def relocate(path):
    if not path or Path(path).exists():
        return path
    for old, new in PATH_MAP:
        if path == old or path.startswith(old + '/'):
            if Path(new + path[len(old):]).exists():
                return new + path[len(old):]
    return path


KANDINSKY = 'kandinsky-community/kandinsky-2-2-decoder-inpaint'
HANDS_NEGATIVE = ('face, facial skin, portrait, eye, eyes, eyelid, eyebrow, nose, nostril, '   # as in
                  'mouth, lips, teeth, tongue, ear, neck, chin, cheek, forehead, facial features, '
                  'lesion, erythema, rash, wound, scar, bad anatomy, deformed, disfigured, '
                  'artificial texture, plastic skin, distorted skin')            # kadinsky_whole_hand.py
GVHD_PROMPT = ('A photograph of healthy, smooth, normal human skin on the {region} '
               'of a patient with chronic graft-versus-host disease.')
PATCH, WIN = 256, 512


def norm(p):
    return '/'.join(str(p).split('/')[-2:])


def load_mask(path, size=256):
    from PIL import Image
    if not path or not Path(path).is_file():
        return None
    with Image.open(path) as im:
        arr = np.asarray(im.convert('L').resize((size, size), Image.Resampling.NEAREST))
    return (arr > 0).astype(np.float32)


def save_png(path, img, mask, a):
    """img (3,H,W) tensor in [0,1]; mask (H,W) or None. Standalone: no axes, no title."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h = img.shape[-1]
    fig = plt.figure(figsize=(h * a.scale / 100, h * a.scale / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img.clamp(0, 1).permute(1, 2, 0).cpu().numpy(), interpolation='lanczos')
    if mask is not None and not a.no_outline and 0 < mask.mean() < 1:
        ax.contour(mask, levels=[0.5], colors=[a.outline_color], linewidths=a.outline_width)
    ax.axis('off')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'  wrote {path}')


# ------------------------------------------------------------------ 1. ResNet
def split_patients(rows):
    """breakdown.test_patients for any split: patient FST from the median ITA of the
    patient's healthy patches in these rows (all patches if none are healthy)."""
    per = {}
    for r in rows:
        b = per.setdefault(r['patient_id'], {'h': [], 'a': []})
        b['a'].append(float(r['ita']))
        if r['label'] == '0':
            b['h'].append(float(r['ita']))
    out = {}
    for pid, b in per.items():
        med = float(np.median(b['h'] or b['a']))
        out[pid] = {'healthy_median_ita': round(med, 2), 'fitzpatrick': fitz(med)}
    return out


def part_resnet(a, out, save=True):
    allmeta = list(csv.DictReader(open(a.metadata, newline='')))
    lo, hi = a.lesion_frac
    pools = {'light_success': [], 'dark_fail': []}
    for split in a.resnet_splits:
        rows = [r for r in allmeta if r['split'] == split]
        meta, patients = {r['image']: r for r in rows}, split_patients(rows)
        pred = Path(a.aug_out) / a.arm / 'resnet' / f'{split}_predictions.csv'
        for r in csv.DictReader(open(pred, newline='')):
            m = meta[norm(r['image'])]
            if r['true_label'] != '1' or not lo <= float(m['erythema_fraction']) <= hi:
                continue
            p = patients[m['patient_id']]
            if group(p['fitzpatrick']) == '1-3' and r['pred_label'] == '1':
                pools['light_success'].append((m, r, p))
            elif p['fitzpatrick'] in a.dark_fst and r['pred_label'] == '0':
                pools['dark_fail'].append((m, r, p))
    rng = np.random.default_rng(a.seed)
    picked = {}
    for kind, pool in pools.items():
        by = {}
        for m, _, p in pool:
            by.setdefault((m['split'], p['fitzpatrick']), set()).add(m['patient_id'])
        print(f'resnet: {len(pool)} {kind} candidates from '
              f'{len({m["patient_id"] for m, _, _ in pool})} patients; (split, FST): patients '
              + ', '.join(f'{k}: {len(v)}' for k, v in sorted(by.items())))
        sel = [pool[i] for i in rng.permutation(len(pool))[:a.n]]
        picked[kind] = sel
        if not save:
            continue
        rows = []
        for k, (m, r, p) in enumerate(sel, 1):
            name = f'{kind}_{k:02d}.png'
            save_png(out / 'resnet' / name, load(Path(a.root) / m['image']),
                     load_mask(Path(a.root) / m['mask']), a)
            rows.append({'file': name, 'split': m['split'], 'fitzpatrick': p['fitzpatrick'],
                         'image': m['image'], 'mask': m['mask'], 'patient_id': m['patient_id'], 'prob_erythema': r['prob_erythema'],
                         'patch_ita': m['ita'], 'patient_median_healthy_ita': p['healthy_median_ita'],
                         'erythema_fraction': m['erythema_fraction']})
        if rows:
            write_csv(out / 'resnet' / f'{kind}.csv', rows)
    return picked


# ------------------------------------------------------------------ 2. cgDDI on hands
@torch.no_grad()
def part_cgddi(a, out):
    lo, hi = a.cgddi_frac
    if not a.hands_root:                     # the data root the cgDDI run recorded
        import json
        cfg = Path(a.cgddi_dir) / 'config.json'
        a.hands_root = relocate(json.loads(cfg.read_text()).get('data_root', '')) if cfg.is_file() else ''
        a.hands_root = a.hands_root or f'{IT}/dataset/hands_fake_disease_nooverlap'
    print(f'cgddi: images from {a.hands_root}')
    cand = []
    for r in csv.DictReader(open(Path(a.cgddi_dir) / 'manifest.csv', newline='')):
        o = (r.get(a.cgddi_column) or '').strip()
        if r.get('split') != a.cgddi_split or (r.get('status') or '').strip() == 'error' or not o:
            continue
        if not (Path(a.cgddi_dir) / o).is_file() or not (r.get('healthy_reference') or '').strip():
            continue
        mask = load_mask(Path(a.hands_root) / r['mask']) if (r.get('mask') or '').strip() else None
        if mask is None or not lo <= mask.mean() <= hi:
            continue
        x = load(Path(a.hands_root) / r['image'])
        ref = load(Path(a.hands_root) / r['healthy_reference'])
        y = load(Path(a.cgddi_dir) / o)
        mt = torch.from_numpy(mask)[None, None]
        gm = float(mk.gmsd(y[None], ref[None], mt)[0])
        l1 = float(mk.masked_mean(mk.l1_maps(y[None], ref[None]), mt)[0])
        lab = lambda t: mk.srgb_to_lab(t.permute(1, 2, 0).numpy())
        de = float(mk.delta_e_2000(lab(y), lab(ref))[mask > 0].mean())
        cand.append({'id': r.get('pair_id') or Path(r['image']).stem, 'patient_id': r.get('patient_id', ''),
                     'image': r['image'], 'mask': r['mask'], 'reference': r['healthy_reference'],
                     'cgddi': o, 'lesion_fraction': round(float(mask.mean()), 4),
                     'gmsd_inside': round(gm, 5), 'l1_inside': round(l1, 5), 'dE2000_inside': round(de, 3)})
    if not cand:
        sys.exit(f'cgddi: no {a.cgddi_split} patch with a reference and lesion fraction in [{lo}, {hi}]')
    write_csv(out / 'cgddi' / 'all_candidates.csv', cand)        # before picks get a file column
    floor = np.percentile([c['dE2000_inside'] for c in cand], a.min_de_pct)
    ok = sorted((c for c in cand if c['dE2000_inside'] >= floor), key=lambda c: c['gmsd_inside'])
    print(f'cgddi: {len(cand)} candidates, {len(ok)} with dE >= {floor:.2f} (p{a.min_de_pct:g})')
    sel, per = [], {}
    for c in ok:
        if per.get(c['patient_id'], 0) >= a.per_patient:
            continue
        per[c['patient_id']] = per.get(c['patient_id'], 0) + 1
        sel.append(c)
        if len(sel) == a.n:
            break
    for k, c in enumerate(sel, 1):
        c = sel[k - 1] = {'file_prefix': f'{k:02d}_{c["id"]}', **c}
        stem = c['file_prefix']
        mask = load_mask(Path(a.hands_root) / c['mask'])
        for tag, p in (('input', Path(a.hands_root) / c['image']), ('cgddi', Path(a.cgddi_dir) / c['cgddi']),
                       ('reference', Path(a.hands_root) / c['reference'])):
            save_png(out / 'cgddi' / f'{stem}_{tag}.png', load(p), mask, a)
    write_csv(out / 'cgddi' / 'picked.csv', sel)


# ------------------------------------------------------------------ 3. try9 factor swaps
@torch.no_grad()
def part_swaps(a, out, sources):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(a.swap_model_py, Path(a.swap_run) / a.ckpt, device)
    train = [r for r in csv.DictReader(open(a.metadata, newline='')) if r['split'] == 'train']
    healthy = sorted((r for r in train if r['label'] == '0' and r.get('ita_valid', '1') == '1'),
                     key=lambda r: -float(r['ita']))                       # light -> dark
    lo, hi = a.lesion_frac
    sick = [r for r in train if r['label'] == '1' and lo <= float(r['erythema_fraction']) <= hi]
    bands = np.array_split(np.arange(len(healthy)), a.k)
    rng = np.random.default_rng(a.seed)
    enc = lambda rows: model.encode(torch.stack([load(Path(a.root) / r['image']) for r in rows]).to(device))
    print(f'swaps: {len(sources)} sources, {a.k} donors per factor, model {a.swap_run}/{a.ckpt} on {device}')
    for k, (m, r, p) in enumerate(sources, 1):
        d = out / 'swaps' / f'src_{k:02d}'
        donors = {'pig': [healthy[rng.choice(b)] for b in bands],
                  'tex': [healthy[i] for i in rng.choice(len(healthy), a.k, replace=False)],
                  'dis': [sick[i] for i in rng.choice(len(sick), a.k, replace=False)],
                  'removed': [healthy[rng.integers(len(healthy))]]}        # healthy donor's mu
        ts, ps, zs = enc([m])
        src = load(Path(a.root) / m['image'])
        src_mask = load_mask(Path(a.root) / m['mask'])
        _, base, *_ = model.decode(ts, ps, zs, return_parts=True)
        save_png(d / 'source.png', src, src_mask, a)
        save_png(d / 'pseudo_healthy.png', base[0].cpu(), src_mask, a)
        made, rows = {}, []                     # factor -> [(image, solid mask, dashed mask, title)]
        for f, ds in donors.items():
            td, pd, zd = enc(ds)
            n = len(ds)
            T, P, Z = ts.expand(n, *ts.shape[1:]), ps.expand(n, -1), zs.expand(n, *zs.shape[1:])
            if f == 'pig':
                P = pd
            elif f == 'tex':
                T = td
            else:                               # 'dis' and 'removed' swap the disease code
                Z = zd
            y = model.decode(T, P, Z).clamp(0, 1).cpu()
            made[f] = []
            for j, (img, dr) in enumerate(zip(y, ds), 1):
                name = 'dis_removed.png' if f == 'removed' else f'{f}_{j}.png'
                if f == 'dis':                  # cyan = the donor's lesion (where disease now is)
                    solid, dashed, outline = load_mask(Path(a.root) / dr['mask']), src_mask, 'donor mask'
                elif f == 'removed':            # nothing should remain inside the source lesion
                    solid, dashed, outline = None, src_mask, 'source mask'
                else:
                    solid, dashed, outline = src_mask, None, 'source mask'
                save_png(d / name, img, solid if solid is not None else dashed, a)
                title = (f'ITA {float(dr["ita"]):.0f}' if f == 'pig' else 'removed' if f == 'removed' else '')
                made[f].append((img, solid, dashed, title))
                rows.append({'file': name, 'factor': f, 'donor_image': dr['image'],
                             'donor_patient': dr['patient_id'], 'donor_label': dr['label'],
                             'donor_ita': dr['ita'], 'outline': outline})
        write_csv(d / 'donors.csv', [{'file': 'source.png', 'factor': 'source', 'donor_image': m['image'],
                                      'donor_patient': m['patient_id'], 'donor_label': '1',
                                      'donor_ita': m['ita'], 'outline': 'source mask'}] + rows)

        # grid (viewing aid): solid cyan = lesion in this image (the donor's for disease swaps),
        # dashed yellow = where the SOURCE lesion was (check what the disease swap retains)
        lines = {'pig': made['pig'], 'tex': made['tex'], 'dis': made['removed'] + made['dis']}
        ncol = a.k + 2
        fig, ax = plt.subplots(3, ncol, figsize=(1.3 * ncol, 4.4))
        for i, f in enumerate(('pig', 'tex', 'dis')):
            cells = [(src, src_mask, None, f'source (p={float(r["prob_erythema"]):.2f})' if i == 0 else '')]
            for j in range(ncol):
                axj = ax[i, j]
                axj.set_xticks([]); axj.set_yticks([])
                if j >= len(cells + lines[f]):
                    axj.axis('off')
                    continue
                img, solid, dashed, title = (cells + lines[f])[j]
                axj.imshow(img.permute(1, 2, 0).numpy())
                if solid is not None and 0 < solid.mean() < 1:
                    axj.contour(solid, levels=[0.5], colors=[a.outline_color], linewidths=0.7)
                if dashed is not None and 0 < dashed.mean() < 1:
                    axj.contour(dashed, levels=[0.5], colors=['#FFD400'], linewidths=0.7, linestyles='--')
                axj.set_title(title, fontsize=6.5, pad=2)
            ax[i, 0].set_ylabel({'pig': 'pigment', 'tex': 'texture', 'dis': 'disease'}[f], fontsize=8)
        fig.text(0.5, 0.005, 'solid cyan: lesion in this image (donor lesion for disease swaps)   '
                 'dashed yellow: source lesion', ha='center', fontsize=6.5)
        fig.tight_layout(pad=0.3, rect=(0, 0.03, 1, 1))
        fig.savefig(d / 'grid.png', dpi=150)
        plt.close(fig)
        print(f'  {d}')


def check_mapping(m, a):
    """Verify that (patch_x, patch_y) locate the saved patch in source_photo exactly.
    Returns (record, photo in the verified orientation or None)."""
    from PIL import Image, ImageOps
    rec = {'image': m['image'], 'source_photo': m['source_photo'], 'patch_x': m['patch_x'],
           'patch_y': m['patch_y'], 'status': 'refused', 'reason': '', 'orientation': '',
           'mean_abs_diff': '', 'best_shift': '', 'photo_size': '', 'mask_agreement': ''}
    try:
        x, y = float(m['patch_x']), float(m['patch_y'])
    except ValueError:
        rec['reason'] = 'patch_x/patch_y not numeric'
        return rec, None
    if x != int(x) or y != int(y):
        rec['reason'] = 'patch_x/patch_y not integers'
        return rec, None
    x, y = int(x), int(y)
    photo = Path(m['source_photo'])
    if not photo.is_file():
        rec['reason'] = 'source_photo missing'
        return rec, None
    with Image.open(Path(a.root) / m['image']) as im:
        patch = np.asarray(im.convert('RGB'), dtype=np.float32)
    if patch.shape[:2] != (PATCH, PATCH):
        rec['reason'] = f'patch is {patch.shape[1]}x{patch.shape[0]}, not {PATCH}x{PATCH}'
        return rec, None
    with Image.open(photo) as im:
        variants = {'raw': im.convert('RGB'), 'exif': ImageOps.exif_transpose(im).convert('RGB')}
    best = None
    for name, img in variants.items():
        arr = np.asarray(img, dtype=np.float32)
        H, W = arr.shape[:2]
        diffs = {}
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                X, Y = x + dx, y + dy
                if 0 <= X and 0 <= Y and X + PATCH <= W and Y + PATCH <= H:
                    diffs[(dx, dy)] = float(np.abs(arr[Y:Y + PATCH, X:X + PATCH] - patch).mean())
        if (0, 0) in diffs and (best is None or diffs[(0, 0)] < best[1]):
            best = (name, diffs[(0, 0)], min(diffs, key=diffs.get), img)
    if best is None:
        rec['reason'] = 'patch window falls outside the photo in both orientations'
        return rec, None
    name, d0, shift, img = best
    rec.update(orientation=name, mean_abs_diff=round(d0, 3), best_shift=str(shift),
               photo_size=f'{img.size[0]}x{img.size[1]}')
    if shift != (0, 0):
        rec['reason'] = f'a shifted crop {shift} fits better than (0, 0)'
    elif d0 > a.map_tol:
        rec['reason'] = f'crop differs from the patch (mean |diff| {d0:.2f} > {a.map_tol})'
    elif img.size[0] < WIN or img.size[1] < WIN:
        rec['reason'] = f'photo smaller than the {WIN}x{WIN} window'
    elif load_mask(Path(a.root) / m['mask']) is None:
        rec['reason'] = 'patch mask missing'
    else:
        # second, independent check: the full-photo lesion mask cropped at the same place
        sm = Path(m.get('source_mask') or '')
        if sm.is_file():
            with Image.open(sm) as im:
                full = np.asarray(im.convert('L')) > 0
            if full.shape != (img.size[1], img.size[0]):
                rec['reason'] = f'source_mask is {full.shape[1]}x{full.shape[0]}, photo is {rec["photo_size"]}'
                return rec, None
            pm = load_mask(Path(a.root) / m['mask']) > 0
            agree = float((full[y:y + PATCH, x:x + PATCH] == pm).mean())
            rec['mask_agreement'] = round(agree, 4)
            if agree < a.mask_tol:
                rec['reason'] = f'source_mask crop agrees with the patch mask on {agree:.3f} < {a.mask_tol}'
                return rec, None
        else:
            rec['mask_agreement'] = 'source_mask not found'
        rec['status'], rec['reason'] = 'verified', ''
        return rec, img
    return rec, None


@torch.no_grad()
def part_cgddi_gvhd(a, out, picked):
    from PIL import Image, ImageDraw
    sets = [(s, k, item) for s in a.gvhd_sets for k, item in enumerate(picked[s], 1)]
    checks, ok = [], []
    for s, k, (m, r, p) in sets:
        rec, img = check_mapping(m, a)
        checks.append({'set': s, 'n': k, **rec})
        if img is not None:
            ok.append((s, k, m, r, img))
    write_csv(out / 'cgddi_gvhd' / 'mapping_check.csv', checks)
    print(f'cgddi_gvhd: mapping verified for {len(ok)} of {len(sets)} patches')
    for c in checks:
        if c['status'] != 'verified':
            print(f'  refused {c["image"]}: {c["reason"]}')
    if not ok:
        sys.exit('REFUSED: no patch maps back to exact pixels of its source photo, so cgDDI '
                 'is not run (see mapping_check.csv).')
    if a.map_check_only:
        return
    from diffusers import AutoPipelineForInpainting
    from diffusers.image_processor import VaeImageProcessor
    from torchvision.transforms import functional as TF
    pipe = AutoPipelineForInpainting.from_pretrained(KANDINSKY, torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    blur = VaeImageProcessor(do_normalize=False, do_binarize=False, do_convert_grayscale=False)
    lab = lambda t: mk.srgb_to_lab(t.permute(1, 2, 0).numpy())
    rows = []
    for s, k, m, r, img in ok:
        x, y = int(float(m['patch_x'])), int(float(m['patch_y']))
        W, H = img.size
        wx, wy = min(max(x - (WIN - PATCH) // 2, 0), W - WIN), min(max(y - (WIN - PATCH) // 2, 0), H - WIN)
        px, py = x - wx, y - wy
        window = img.crop((wx, wy, wx + WIN, wy + WIN))
        pm = load_mask(Path(a.root) / m['mask'])
        wm = np.zeros((WIN, WIN), np.uint8)
        wm[py:py + PATCH, px:px + PATCH] = (pm > 0) * 255
        mask_img = blur.blur(Image.fromarray(np.repeat(wm[..., None], 3, -1), 'RGB'), blur_factor=6)
        region = m.get('body_region') or 'body'
        gen = torch.Generator(device='cpu').manual_seed(a.cgddi_seed)
        pred = pipe(prompt=GVHD_PROMPT.format(region=region), negative_prompt=HANDS_NEGATIVE,
                    image=window, mask_image=mask_img, generator=gen,
                    num_inference_steps=a.cgddi_steps).images[0].convert('RGB')
        resized = pred.size != window.size
        if resized:                                    # as kadinsky_whole_hand.py does
            pred = pred.resize(window.size, Image.Resampling.LANCZOS)
        xin = load(Path(a.root) / m['image'])
        yout = TF.to_tensor(pred.crop((px, py, px + PATCH, py + PATCH)))
        inside, outside = pm > 0, pm == 0
        L_in, L_x = lab(yout), lab(xin)
        fill, surround = L_in[inside].mean(0), L_x[outside].mean(0)
        stem = f'{s}_{k:02d}'
        save_png(out / 'cgddi_gvhd' / f'{stem}_input.png', xin, pm, a)
        save_png(out / 'cgddi_gvhd' / f'{stem}_cgddi.png', yout, pm, a)
        for tag, im in (('window_input', window), ('window_cgddi', pred)):
            im = im.copy()
            ImageDraw.Draw(im).rectangle((px, py, px + PATCH - 1, py + PATCH - 1), outline=a.outline_color)
            im.save(out / 'cgddi_gvhd' / f'{stem}_{tag}.png')
        rows.append({'file_prefix': stem, 'image': m['image'], 'patient_id': m['patient_id'],
                     'body_region': region, 'prob_erythema': r['prob_erythema'],
                     'lesion_fraction': round(float(inside.mean()), 4),
                     'window_xy': f'{wx},{wy}', 'patch_in_window_xy': f'{px},{py}',
                     'kandinsky_output_resized': resized,
                     'dE2000_fill_vs_surround': round(float(mk.delta_e_2000(fill, surround)), 3),
                     'ita_fill': round(float(mk.ita_degrees(fill)), 2),
                     'ita_surround': round(float(mk.ita_degrees(surround)), 2),
                     'dE2000_outside_lesion_change': round(float(
                         mk.delta_e_2000(L_in, L_x)[outside].mean()), 3)})
        print(f'  {stem}: dE fill vs surround {rows[-1]["dE2000_fill_vs_surround"]}')
    write_csv(out / 'cgddi_gvhd' / 'picked.csv', rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', nargs='+', default=['resnet', 'cgddi', 'swaps', 'cgddi_gvhd'],
                    choices=['resnet', 'cgddi', 'swaps', 'cgddi_gvhd'])
    ap.add_argument('--out', default=f'{W}/final_paper/figure_examples')
    ap.add_argument('--n', type=int, default=20, help='examples per kind')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--scale', type=int, default=4, help='PNG size = patch size x scale')
    ap.add_argument('--outline_color', default='#00E5FF')
    ap.add_argument('--outline_width', type=float, default=0.8)
    ap.add_argument('--no_outline', action='store_true')
    g = ap.add_argument_group('1. resnet / 3. swaps (GVHD)')
    g.add_argument('--aug_out', default=f'{W}/final_paper/gvhd_augmentation')
    g.add_argument('--arm', default='none')
    g.add_argument('--metadata', default=f'{ROOT}/XXXX-34')
    g.add_argument('--root', default=ROOT)
    g.add_argument('--lesion_frac', type=float, nargs=2, default=(0.05, 0.9), metavar=('LO', 'HI'))
    g.add_argument('--resnet_splits', nargs='+', default=['test'], choices=['test', 'val'])
    g.add_argument('--dark_fst', nargs='+', default=['4', '5', '6'], choices=['4', '5', '6'],
                   help='patient FST counted as dark for dark_fail, e.g. 5 6')
    g.add_argument('--swap_run', default=f'{W}/gvhd_experiments_ablation/try9_soft_dice_rmmd')
    g.add_argument('--swap_model_py', default=str(REPO / 'try9' / 'model.py'))
    g.add_argument('--ckpt', default='best_auroc.pt')
    g.add_argument('--k', type=int, default=5, help='donors per factor')
    g = ap.add_argument_group('4. cgddi_gvhd')
    g.add_argument('--gvhd_sets', nargs='+', default=['dark_fail', 'light_success'],
                   choices=['dark_fail', 'light_success'])
    g.add_argument('--map_tol', type=float, default=1.0,
                   help='max mean |crop - patch| in grey levels (0-255) to accept the mapping')
    g.add_argument('--mask_tol', type=float, default=0.99,
                   help='min pixel agreement between the source_mask crop and the patch mask')
    g.add_argument('--map_check_only', action='store_true')
    g.add_argument('--cgddi_seed', type=int, default=42)
    g.add_argument('--cgddi_steps', type=int, default=50)
    g = ap.add_argument_group('2. cgddi (hands)')
    g.add_argument('--cgddi_dir', default=f'{IT}/experiments/cgddi_whole_hand_patches')
    g.add_argument('--cgddi_column', default='pseudo_healthy_output')
    g.add_argument('--hands_root', default='',
                   help="default: the data_root in the cgDDI run's config.json "
                        '(relocated), else inpaint_test_info/dataset/hands_fake_disease_nooverlap')
    g.add_argument('--cgddi_split', default='test')
    g.add_argument('--cgddi_frac', type=float, nargs=2, default=(0.2, 0.6), metavar=('LO', 'HI'))
    g.add_argument('--min_de_pct', type=float, default=50, help='dE percentile floor (colour clearly off)')
    g.add_argument('--per_patient', type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    if {'resnet', 'swaps', 'cgddi_gvhd'} & set(a.parts):   # these start from the part-1 picks
        picked = part_resnet(a, out, save='resnet' in a.parts)
    if 'cgddi' in a.parts:
        part_cgddi(a, out)
    if 'swaps' in a.parts:
        part_swaps(a, out, picked['dark_fail'])
    if 'cgddi_gvhd' in a.parts:
        part_cgddi_gvhd(a, out, picked)
    print(f'done: {out}')


if __name__ == '__main__':
    main()
