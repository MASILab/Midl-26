#!/usr/bin/env python3
"""Make the synthetic patches listed in PLAN_DIR/plan.csv.

  --model_dir RUN  pigmentation swap with a trained tryN run (RUN/best_auroc.pt;
                   architecture args read from the checkpoint): texture T and disease
                   code mu from the source, pigmentation P from the row's donor:
                       x' = D(T_src, P_donor, mu_src)
                   T and mu are the source's, so the source lesion mask stays valid.
                   Plan column "mode" (plans disease, balanced_anylabel_ptd,
                   balanced_healthy_pt, random_ptd, random_healthy_pt) picks the ONE
                   swapped factor per row:
                       pig (or empty)  D(T_src,   P_donor, mu_src)
                       tex             D(T_donor, P_src,   mu_src)    mask = source's
                       dis             D(T_src,   P_src,   mu_donor)  mask = donor's
                                       (plan.py writes label 1 and the donor's mask)
                       pigtex          D(T_tdonor, P_donor, mu_src)   mask = source's
                                       (T from the row's tex_donor_image, the v2 plans)
  --scci           SCCI, run exactly as XXXX-5 ran it (run_scci_seeds.sh): same code,
                   env, checkpoint, config, donor latents, `--sampling-mode direct -r 1`.
                   Only the source list and the donor pool change: one SCCI run per
                   donor pool of the plan (source list = that pool's rows,
                   --csv-file-list = PLAN_DIR/pools/<pool>.csv). SCCI draws each donor
                   uniformly from the pool itself, as the plan did for the models.
                   SCCI writes its logs under OUT/scci/<pool>/ (its cwd), nowhere else.
  (neither)        rows without a donor are real duplicates (dup_balanced)

Writes OUT/aug_list.csv: path, plan columns, ita_source / ita_aug (ITA of the
patch's mean CIELAB L*, b*; diagnostic), and for rows with a mask a_lesion_aug /
a_lesion_source: mean CIELAB a* inside the row's mask minus outside it, in the output
and in the source (lesion redness; diagnostic only, nothing is filtered on it); the
log prints its mean per cell and mode. The log prints how this ITA agrees with
the metadata ITA of the same sources, so you can see whether it is comparable.
"""
import argparse
import csv
import importlib.util
import inspect
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image

REPO = Path(__file__).resolve().parents[1]
XXXX-5 = Path('XXXX-27/XXXX-5')
SCCI_DIR = Path('/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/experiment')
SCCI_TEMPLATE_LINES = {     # lines of XXXX-5's gvhd_augment20_s2.yaml that change, and to what
    'source': '    csv: /XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv',
    'save': '  save: gvhd_augment20_s2',
}


def load_model(model_py, ckpt_path, device):
    spec = importlib.util.spec_from_file_location('aug_model', str(model_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt['args'] if isinstance(ckpt['args'], dict) else vars(ckpt['args'])
    params = inspect.signature(mod.Model.__init__).parameters
    model = mod.Model(**{k: cfg[k] for k in params if k != 'self' and k in cfg})
    model.load_state_dict(ckpt['model'], strict=True)
    return model.to(device).eval()


def load(path, size=256):
    with Image.open(path) as im:
        return TF.to_tensor(TF.resize(im.convert('RGB'), [size, size]))


def lab(x):
    """CIELAB maps (L, a, b), each (H, W), of an sRGB patch (3, H, W) in [0, 1]."""
    x = x.clamp(0, 1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]])
    xyz = torch.einsum('chw,dc->dhw', lin, M) / torch.tensor([0.95047, 1.0, 1.08883]).view(3, 1, 1)
    f = torch.where(xyz > 216 / 24389, xyz.clamp(min=1e-8) ** (1 / 3), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def ita(x):
    """ITA (deg) of the patch's mean CIELAB L*, b*: atan2(L - 50, b)."""
    L, _, b = lab(x)
    return math.degrees(math.atan2(float(L.mean()) - 50, float(b.mean())))


def a_lesion(x, mask):
    """Mean a* inside mask minus outside (lesion redness); '' if mask is empty or full."""
    if mask is None or mask.all() or not mask.any():
        return ''
    a = lab(x)[1]
    return round(float(a[mask].mean() - a[~mask].mean()), 2)


def run_scci(rows, plan_dir, out, a):
    """One SCCI run per donor pool. Returns {(pool, source_image): output path}."""
    template = Path(a.scci_template).read_text()
    for key, line in SCCI_TEMPLATE_LINES.items():
        assert template.count(line + '\n') == 1, f'{a.scci_template}: expected one line {line!r}'
    outputs = {}
    by_pool = defaultdict(list)
    for r in rows:
        by_pool[r['pool']].append(r)
    for pool, prs in sorted(by_pool.items()):
        d = (out / 'scci' / pool).resolve()
        d.mkdir(parents=True, exist_ok=True)
        with open(d / 'sources.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['name'])
            w.writerows([r['source_image']] for r in prs)
        cfg = template.replace(SCCI_TEMPLATE_LINES['source'] + '\n', f'    csv: {d / "sources.csv"}\n')
        cfg = cfg.replace(SCCI_TEMPLATE_LINES['save'] + '\n', f'  save: scci_{pool}\n')
        (d / 'config.yaml').write_text(cfg)
        img_dir = d / 'images'
        for r in prs:
            (img_dir / Path(r['source_image']).parent).mkdir(parents=True, exist_ok=True)
        expected = {(pool, r['source_image']): img_dir / f"{r['source_image'].split('.')[0]}_aug_000.png" for r in prs}
        if not all(p.exists() for p in expected.values()):
            cmd = [a.scci_py, str(Path(a.scci_code) / 'main_augmenting_dataset.py'),
                   '-c', str(d / 'config.yaml'), '-o', str(img_dir), '-r', '1',
                   '--sampling-mode', 'direct', '--latent-dir', a.scci_latents,
                   '--csv-file-list', str((plan_dir / 'pools' / f'{pool}.csv').resolve())]
            print('SCCI:', ' '.join(cmd), f'(cwd {d})', flush=True)
            subprocess.run(cmd, cwd=d, check=True)
        missing = [p for p in expected.values() if not p.exists()]
        assert not missing, f'SCCI pool {pool}: {len(missing)} outputs missing, e.g. {missing[:2]}'
        outputs.update(expected)
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan_dir', required=True)
    ap.add_argument('--root', required=True, help='patch root (metadata image paths are relative to it)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--model_dir')
    ap.add_argument('--model_py', default=str(REPO / 'try10' / 'model.py'))
    ap.add_argument('--ckpt', default='best_auroc.pt')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--scci', action='store_true')
    ap.add_argument('--scci_py', default=str(XXXX-5 / 'conda/envs/scci/bin/python'))
    ap.add_argument('--scci_code', default=str(XXXX-5 / 'code/disentangle-skin-colour'))
    ap.add_argument('--scci_template', default=str(XXXX-5 / 'skin_init_2/gvhd_augment20_s2.yaml'))
    ap.add_argument('--scci_latents', default=str(SCCI_DIR / 'gvhd_latents/latents'))
    a = ap.parse_args()
    assert not (a.scci and a.model_dir), 'choose --scci or --model_dir'
    root, out, plan_dir = Path(a.root), Path(a.out_dir), Path(a.plan_dir)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(plan_dir / 'plan.csv', newline='')))
    if a.scci or a.model_dir:
        assert all(r['donor_image'] for r in rows), 'this plan has no donors (dup_balanced?)'
    if a.scci:
        assert all(r.get('mode', '') in ('', 'pig') for r in rows), 'SCCI only swaps pigmentation'

    scci_out = run_scci(rows, plan_dir, out, a) if a.scci else {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(a.model_py, Path(a.model_dir) / a.ckpt, device) if a.model_dir else None

    written = []
    for s in range(0, len(rows), a.batch):
        chunk = rows[s:s + a.batch]
        src = torch.stack([load(root / r['source_image']) for r in chunk])
        if model is not None:
            don = torch.stack([load(root / r['donor_image']) for r in chunk])
            mode = [r.get('mode') or 'pig' for r in chunk]
            assert set(mode) <= {'pig', 'tex', 'dis', 'pigtex'}, set(mode)
            with torch.no_grad():
                ts, ps, ms = model.encode(src.to(device))
                td, pd, md = model.encode(don.to(device))
                if any(r.get('tex_donor_image') for r in chunk):     # pigtex: its own T donor
                    tt = model.encode(torch.stack([load(root / (r.get('tex_donor_image') or r['donor_image']))
                                                   for r in chunk]).to(device))[0]
                else:
                    tt = td
                pick = lambda s, d, ms_: torch.where(        # donor's factor in rows whose mode is in ms_
                    torch.tensor([x in ms_ for x in mode], device=device).view(-1, *[1] * (s.dim() - 1)), d, s)
                aug = model.decode(pick(ts, tt, ('tex', 'pigtex')), pick(ps, pd, ('pig', 'pigtex')),
                                   pick(ms, md, ('dis',))).clamp(0, 1).cpu()
        for j, r in enumerate(chunk):
            if model is not None:
                path = out / 'images' / f'{s + j:05d}_{Path(r["source_image"]).stem}.png'
                save_image(aug[j], path)
                x = aug[j]
            elif a.scci:
                path = scci_out[(r['pool'], r['source_image'])]
                x = load(path)
            else:                                                    # real duplicate
                path, x = root / r['source_image'], src[j]
            m = load(root / r['mask'])[0] > 0.5 if r.get('mask') else None
            written.append({**r, 'path': str(path.resolve()),
                            'ita_source': round(ita(src[j]), 2), 'ita_aug': round(ita(x), 2),
                            'a_lesion_aug': a_lesion(x, m), 'a_lesion_source': a_lesion(src[j], m)})
        print(f'{len(written)}/{len(rows)}', flush=True)

    with open(out / 'aug_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(written[0]))
        w.writeheader()
        w.writerows(written)
    meta, mine = (np.array([float(r[k]) for r in written]) for k in ('ita_source_meta', 'ita_source'))
    print(f'ITA check on sources: this script vs metadata: mean |diff| {np.abs(meta - mine).mean():.2f} deg, '
          f'corr {np.corrcoef(meta, mine)[0, 1]:.3f}')
    if written[0]['ita_donor_meta']:
        for cell in sorted({r['cell'] for r in written}):
            c = [r for r in written if r['cell'] == cell]
            print(f"  cell {cell}: mean ITA source {np.mean([r['ita_source'] for r in c]):6.1f}  "
                  f"output {np.mean([r['ita_aug'] for r in c]):6.1f}  "
                  f"donor pool (metadata ITA of the plan's draws) "
                  f"{np.mean([float(r['ita_donor_meta']) for r in c]):6.1f}")
    groups = defaultdict(list)
    for r in written:
        if r['label'] == '1' and r['a_lesion_aug'] != '':
            groups[(r['cell'], r.get('mode') or 'pig')].append((r['a_lesion_aug'], r['a_lesion_source']))
    if groups:
        print('lesion redness (a* inside mask - outside), erythema rows; source = before the swap '
              '(for dis rows: the healthy source under the donor mask)')
        for k, v in sorted(groups.items()):
            print(f'  {k[0]:8s} {k[1]:7s} n={len(v):4d}  output {np.mean([x for x, _ in v]):6.2f}  '
                  f'source {np.mean([y for _, y in v]):6.2f}')
    print('wrote', out / 'aug_list.csv')


if __name__ == '__main__':
    main()
