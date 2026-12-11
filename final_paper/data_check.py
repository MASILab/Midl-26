#!/usr/bin/env python3
"""Real data counts and split checks for every model of the GVHD augmentation study.
Read-only (opens files, writes nothing); Python 3 standard library only.

  python3 final_paper/data_check.py | tee final_paper_data_check.txt

0. --compare (default: the repo's try7/XXXX-34): is that copy the same as the GVHD
   metadata? Byte-identical, else every image and every column compared.
1. Labeled patch set (ROOT/XXXX-34), the one source of the train/val/test split:
   patients, photos, healthy/erythema patches per split and per tone group; every patient
   and photo in exactly one split; erythema patches have masks; files exist.
2. Generators: each trained run behind an arm (OUT/<arm>/generator.txt -> run dir ->
   config.json): its --data_root must be this metadata, its unlabeled data as in 3.
   SCCI: every image in its training list / latent list / earlier source list must be
   in the labeled train split.
3. Unlabeled patch set (the runs' unlabeled_root, else --unlabeled): its patients, how they
   overlap the labeled ones, and what the generators' unlabeled loss actually used (same
   filter as UnlabeledPatches in try7/try9/try10 utils.py: train split, labeled val/test
   patients and photos dropped, skin_fraction >= unlab_min_skin).
4. Every arm in --out: ResNet data, predictions, nnU-Net raw split, the split file nnU-Net
   actually reads (preprocessed/.../splits_final.json), nnU-Net's own training log, and
   Dice cases, each checked against the metadata split; counts per arm.
Ends with ALL CHECKS PASSED or the list of failures (exit code 1).
"""
import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = '/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease'
FINAL = '/XXXX-31/XXXX-11/XXXX-1/workspace-2/final_paper'
SCCI = '/XXXX-31/XXXX-11/XXXX-5/scci'
SCCI_EXP = '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_gvhd/experiment'
CUT = 28.0
SPLITS = ('train', 'val', 'test')
D = 'Dataset600_GVHD'
FAILS = []


def fail(msg):
    FAILS.append(msg)
    print(f'  FAIL {msg}')


def check(cond, msg):
    print(f'  {"ok  " if cond else "FAIL"} {msg}')
    if not cond:
        FAILS.append(msg)
    return cond


def stem(p):
    """'<anything>/<set dir>/<name>.png' -> '<name>' (file names are unique in the metadata)."""
    return str(p).strip().replace('\\', '/').rsplit('/', 1)[-1].rsplit('.', 1)[0]


def read_csv(p):
    with open(p, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def patient_groups(rows):
    """plan.py / quick_ci.py rule: median ITA of the patient's healthy patches (else all)."""
    ita = defaultdict(lambda: ([], []))
    for r in rows:
        h, e = ita[r['patient_id']]
        e.append(float(r['ita']))
        if r['label'] == '0':
            h.append(float(r['ita']))
    return {p: 'light' if statistics.median(h or e) > CUT else 'dark' for p, (h, e) in ita.items()}


def table(head, rows):
    w = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    for r in [head] + rows:
        print('  ' + '  '.join(str(x).rjust(n) for x, n in zip(r, w)))


def rate(e, n):
    return f'{e / n:.3f}' if n else '-'


# ------------------------------------------------------------------------------ 0
def compare(study, other):
    print(f'\n=== 0. Is {other} the same as the GVHD metadata?')
    if not Path(other).is_file():
        fail(f'{other} not found')
        return
    h = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (study, other)]
    if h[0] == h[1]:
        check(True, f'byte-identical to {study} (sha256 {h[0][:16]})')
        return
    print(f'  info not byte-identical (sha256 {h[0][:16]} vs {h[1][:16]}); comparing rows')
    A = {r['image']: r for r in read_csv(study)}
    B = {r['image']: r for r in read_csv(other)}
    cols = [c for c in read_csv(study)[0] if c in next(iter(B.values()))]
    extra = sorted(set(next(iter(B.values()))) ^ set(next(iter(A.values()))))
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))
    diff = Counter(c for k in set(A) & set(B) for c in cols if A[k][c].strip() != B[k][c].strip())
    if extra:
        print(f'  info columns in only one file: {extra}')
    check(not only_a and not only_b, f'same {len(A)} images' + (
        f' (only in GVHD: {len(only_a)}, e.g. {only_a[:2]}; only in copy: {len(only_b)}, e.g. {only_b[:2]})'
        if only_a or only_b else ''))
    check(not diff, f'every shared column equal for every image ({", ".join(cols)})' + (
        f'; differing values per column: {dict(diff)}' if diff else ''))


# ------------------------------------------------------------------------------ 1
def labeled(a):
    print(f'\n=== 1. Labeled patch set: {a.metadata}')
    meta = read_csv(a.metadata)
    need = {'image', 'label', 'mask', 'patient_id', 'split', 'source_photo', 'ita'}
    if not check(need <= set(meta[0]), f'columns {sorted(need)} present'):
        sys.exit(1)
    check({r['split'] for r in meta} <= set(SPLITS), f'splits are only {SPLITS}: {sorted({r["split"] for r in meta})}')
    check({r['label'] for r in meta} <= {'0', '1'}, 'labels are 0/1')
    names = Counter(stem(r['image']) for r in meta)
    check(max(names.values()) == 1, f'{len(meta)} patches, file names unique')
    by = defaultdict(set)
    for r in meta:
        by[('patient', r['patient_id'])].add(r['split'])
        by[('photo', r['source_photo'])].add(r['split'])
    for kind in ('patient', 'photo'):
        multi = [k for (t, k), s in by.items() if t == kind and len(s) > 1]
        check(not multi, f'every {kind} in exactly one split' + (f' ({len(multi)} are not, e.g. {multi[:3]})' if multi else ''))
    no_mask = sum(1 for r in meta if r['label'] == '1' and not r['mask'])
    check(no_mask == 0, f'every erythema patch has a mask ({no_mask} without)')
    print(f'  info healthy patches with a mask file listed: {sum(1 for r in meta if r["label"] == "0" and r["mask"])}')
    if 'has_annotation' in meta[0]:
        print(f'  info has_annotation: {dict(Counter(r["has_annotation"] for r in meta))}')
    if not a.no_files:
        root = Path(a.root)
        miss_i = [r['image'] for r in meta if not (root / r['image']).is_file()]
        miss_m = [r['mask'] for r in meta if r['mask'] and not (root / r['mask']).is_file()]
        check(not miss_i, f'all {len(meta)} images exist under {root}' + (f' ({len(miss_i)} missing, e.g. {miss_i[:2]})' if miss_i else ''))
        check(not miss_m, 'all masks exist' + (f' ({len(miss_m)} missing, e.g. {miss_m[:2]})' if miss_m else ''))

    group = patient_groups(meta)
    print(f'\n  Per split (tone group = patient median ITA of healthy patches, light = ITA > {CUT:g}):')
    rows, tot = [], Counter()
    for s in SPLITS + ('all',):
        R = [r for r in meta if s == 'all' or r['split'] == s]
        P = {r['patient_id'] for r in R}
        h = sum(r['label'] == '0' for r in R); e = len(R) - h
        rows.append([s, len(P), sum(group[p] == 'light' for p in P), sum(group[p] == 'dark' for p in P),
                     len({r['source_photo'] for r in R}), h, e, len(R), rate(e, len(R))])
    table(['split', 'patients', 'light', 'dark', 'photos', 'healthy', 'erythema', 'patches', 'ery rate'], rows)
    print('\n  Per split x tone group (patches):')
    rows = []
    for s in SPLITS:
        for g in ('light', 'dark'):
            R = [r for r in meta if r['split'] == s and group[r['patient_id']] == g]
            h = sum(r['label'] == '0' for r in R); e = len(R) - h
            rows.append([s, g, len({r['patient_id'] for r in R}), h, e, len(R), rate(e, len(R))])
    table(['split', 'group', 'patients', 'healthy', 'erythema', 'patches', 'ery rate'], rows)
    print(f'\n  nnU-Net cases (erythema patches with a mask): ' + ', '.join(
        f'{s} {sum(1 for r in meta if r["split"] == s and r["label"] == "1" and r["mask"])}' for s in SPLITS))
    print(f'  augmentation budget (20% of train): {round(0.2 * sum(r["split"] == "train" for r in meta))}')
    return meta


# ------------------------------------------------------------------------------ 3
def unlabeled(meta, root, min_skins):
    print(f'\n=== 3. Unlabeled patch set: {root}')
    p = Path(root) / 'XXXX-34'
    if not p.is_file():
        fail(f'{p} not found')
        return
    U = read_csv(p)
    print(f'  {len(U)} patches, columns: {", ".join(U[0])}')
    lab = {s: {r['patient_id'] for r in meta if r['split'] == s} for s in SPLITS}
    lab_photo = {s: {stem(r['source_photo']) for r in meta if r['split'] == s} for s in SPLITS}
    allL = set().union(*lab.values())
    rows = []
    for s in sorted({r['split'] for r in U}):
        R = [r for r in U if r['split'] == s]
        P = {r['patient_id'] for r in R}
        rows.append([s, len(P), len({r.get('source_photo', '') for r in R}), len(R)] +
                    [len(P & lab[t]) for t in SPLITS] + [len(P - allL)])
    table(['unlab split', 'patients', 'photos', 'patches', 'in lab train', 'in lab val', 'in lab test', 'not labeled'], rows)
    allU = {r['patient_id'] for r in U}
    print(f'  patients: labeled {len(allL)}, unlabeled {len(allU)}, both {len(allL & allU)}, '
          f'union {len(allL | allU)}')
    print(f'  example ids: labeled {sorted(allL)[:3]}, unlabeled {sorted(allU)[:3]}')
    up = {s: {r['patient_id'] for r in U if r['split'] == s} for s in SPLITS}
    check(up['train'].isdisjoint(up['val'] | up['test']), 'unlabeled train patients not in unlabeled val/test')
    ex_p = lab['val'] | lab['test']
    ex_f = {r['source_photo'] for r in meta if r['split'] in ('val', 'test')}
    for ms in min_skins:
        kept, leak, skin = [], 0, 0
        for r in U:
            if r['split'] != 'train':
                continue
            if r['patient_id'] in ex_p or (r.get('source_photo') or '') in ex_f:
                leak += 1
                continue
            if float(r.get('skin_fraction') or 1.0) < ms:
                skin += 1
                continue
            kept.append(r)
        P = {r['patient_id'] for r in kept}
        print(f'\n  Used by the generators\' unlabeled loss (unlab_min_skin {ms:g}): {len(kept)} train patches, '
              f'{len(P)} patients ({len(P & lab["train"])} also labeled-train, {len(P - allL)} unlabeled only); '
              f'dropped {leak} for leakage, {skin} for skin_fraction < {ms:g}')
        bad_p = P & ex_p
        bad_f = {stem(r.get('source_photo', '')) for r in kept} & (lab_photo['val'] | lab_photo['test'])
        check(not bad_p, 'no labeled val/test patient in it')
        check(not bad_f, 'no labeled val/test photo in it (matched by photo file name)'
              + (f' ({len(bad_f)} found, e.g. {sorted(bad_f)[:2]})' if bad_f else ''))


# ------------------------------------------------------------------------------ 2
def gen_of(arm_dir, arms):
    """generator.txt -> ('scci'|'none'|'duplicates'|'model', run dir or None), following blends."""
    g = arm_dir / 'generator.txt'
    if not g.is_file():
        return ('?', None)
    t = g.read_text().split()
    if not t:
        return ('?', None)
    if t[0] in ('none', 'duplicates', 'scci'):
        return (t[0], None)
    if t[0] == 'scci_unlab' and len(t) > 1:          # run_scci_unlab.sh: WORK/experiment/<save>/model/latest.pt
        return ('scci_unlab', Path(t[1]).parents[3])
    if t[0] == 'blend' and len(t) > 3:
        parent = Path(t[3]).parent.parent
        return gen_of(parent, arms)
    if len(t) > 1 and t[1].endswith('.pt'):
        return ('model', Path(t[1]).parent)
    return ('?', None)


def generators(meta, a, arm_dirs):
    print('\n=== 2. Generators')
    runs, unlab_works = {}, {}
    for name, d in arm_dirs:
        kind, run = gen_of(d, arm_dirs)
        if kind == 'model':
            runs.setdefault(run, []).append(name)
        if kind == 'scci_unlab':
            unlab_works.setdefault(run, []).append(name)
    meta_map = {stem(r['image']): (r['split'], r['label'], r['patient_id']) for r in meta}
    min_skins, unlab_roots = set(), set()
    for run, names in sorted(runs.items()):
        print(f'\n  {run}  (arms: {len(names)})')
        cfg = run / 'config.json'
        if not cfg.is_file():
            fail(f'{cfg} not found: cannot tell what {run.name} was trained on')
            continue
        c = json.loads(cfg.read_text())
        dr = c.get('data_root')
        print(f'    data_root {dr}; unlabeled_root {c.get("unlabeled_root")}; w_unsup {c.get("w_unsup")}; '
              f'unlab_min_skin {c.get("unlab_min_skin")}')
        if dr and Path(dr, 'XXXX-34').resolve() == Path(a.metadata).resolve():
            ok_ = True
        elif dr and Path(dr, 'XXXX-34').is_file():
            other = {stem(r['image']): (r['split'], r['label'], r['patient_id'])
                     for r in read_csv(Path(dr, 'XXXX-34'))}
            ok_ = other == meta_map
        else:
            ok_ = False
        check(ok_, f'{run.name}: trained on the same labeled split (data_root metadata = study metadata)')
        if c.get('unlabeled_root') and (c.get('w_unsup') or 0) > 0:
            unlab_roots.add(str(Path(c['unlabeled_root'])))
            min_skins.add(float(c.get('unlab_min_skin', 0.8)))
        print('    checkpoint used: best_auroc.pt = best AUROC on the labeled val split (train.py); test split not used for selection')

    print('\n  SCCI (XXXX-5): every listed image must be a labeled train patch')
    split_of = {stem(r['image']): r['split'] for r in meta}
    lists = [(f'{a.scci_dir}/gvhd_train.csv', 'SCCI model training list (gvhd_scci.yaml)', True),
             (f'{a.scci_dir}/gvhd_train_rel.csv', 'SCCI latent list (gvhd_latents config)', True),
             (f'{a.scci_latents}/fnames.txt', 'images with an SCCI latent (donor restriction)', False),
             (f'{a.scci_dir}/gvhd_aug20_rel.csv', 'earlier 20% source list (random arms)', True)]
    for path, what, must_train in lists:
        p = Path(path)
        if not p.is_file():
            fail(f'{p} not found ({what})')
            continue
        if p.suffix == '.txt':
            lines = p.read_text().splitlines()
            hdr = [i for i, l in enumerate(lines) if l.startswith('#')]
            names = [l for l in lines[(max(hdr) + 1 if hdr else 0):] if l.strip()]
        else:
            rows = read_csv(p)
            col = 'name' if 'name' in rows[0] else list(rows[0])[0]
            names = [r[col] for r in rows]
        c = Counter(split_of.get(stem(n), 'not in metadata') for n in names)
        print(f'    {what}: {p} -> {len(names)} images: {dict(c)}')
        if must_train:
            check(set(c) <= {'train', 'val'}, f'{p.name}: no test or unknown images')
            if c.get('val'):
                print(f'  WARN {p.name}: includes {c["val"]} val patches (unlabeled use; the retrained SCCI drops them)')
        else:
            print('    (donor pools are built from train patches only, so non-train latents are never used)')
    for work, names in sorted(unlab_works.items()):
        print(f'\n  SCCI retrained with unlabeled patches: {work}  (arms: {len(names)})')
        tl = work / 'train_list.csv'
        if not tl.is_file():
            fail(f'{tl} not found')
            continue
        T = read_csv(tl)
        lab = [r for r in T if r['source'] == 'labeled']
        unl = [r for r in T if r['source'] == 'unlabeled']
        print(f'    train_list.csv: {len(lab)} labeled + {len(unl)} unlabeled patches '
              f'({len({r["patient_id"] for r in unl})} patients)')
        check(len(lab) + len(unl) == len(T), 'every row is labeled or unlabeled')
        check(all(split_of.get(stem(r['name'])) == 'train' for r in lab), 'labeled rows: only labeled train patches')
        vt_p = {r['patient_id'] for r in meta if r['split'] in ('val', 'test')}
        vt_f = {stem(r['source_photo']) for r in meta if r['split'] in ('val', 'test')}
        check(not ({r['patient_id'] for r in unl} & vt_p), 'unlabeled rows: no labeled val/test patient')
        check(not ({stem(r['source_photo']) for r in unl} & vt_f), 'unlabeled rows: no labeled val/test photo (by file name)')
    cfgs = sorted(Path(SCCI_EXP).glob('gvhd_scci/**/*.y*ml')) if Path(SCCI_EXP).is_dir() else []
    for cf in cfgs[:5]:
        csvs = [l.strip() for l in cf.read_text().splitlines() if l.strip().startswith(('csv:', 'root:'))]
        print(f'    saved SCCI config {cf}: {csvs}')
    if not cfgs:
        print(f'    (no saved config under {SCCI_EXP}/gvhd_scci; training list taken from the repo copy of gvhd_scci.yaml)')
    return sorted(min_skins) or [1.0], sorted(unlab_roots)


# ------------------------------------------------------------------------------ 4
def arms(meta, a, arm_dirs):
    print('\n=== 4. Arms (ResNet + nnU-Net), every split checked against the metadata')
    meta_map = {stem(r['image']): (r['split'], r['label'], r['patient_id']) for r in meta}
    keys = {s: {stem(r['image']) for r in meta if r['split'] == s} for s in SPLITS}
    pats = {s: {r['patient_id'] for r in meta if r['split'] == s} for s in SPLITS}
    nn_real = {stem(r['image']): r['split'] for r in meta if r['label'] == '1' and r['mask']}
    out = []
    for name, d in arm_dirs:
        print(f'\n  {name}  ({d})')
        row = [name]
        # ---- ResNet data
        rp = d / 'resnet_data' / 'XXXX-34'
        if rp.is_file():
            R = read_csv(rp)
            real = [r for r in R if not r['set_id'].endswith('_aug')]
            syn = [r for r in R if r['set_id'].endswith('_aug')]
            m = {stem(r['image']): (r['split'], r['label'], r['patient_id']) for r in real}
            diff = sum(1 for k in meta_map if m.get(k) != meta_map[k]) + len(set(m) - set(meta_map))
            check(len(real) == len(meta) and diff == 0,
                  f'ResNet real rows = metadata (split, label, patient) ({len(real)} rows, {diff} differ)')
            check(all(r['split'] == 'train' for r in syn), f'ResNet synthetic rows ({len(syn)}) all in train')
            check({r['patient_id'] for r in syn} <= pats['train'], 'synthetic rows come from train patients')
            for s in SPLITS:
                S = [r for r in R if r['split'] == s]
                row += [sum(r['label'] == '0' for r in S), sum(r['label'] == '1' for r in S)]
            row.insert(3, len(syn))
        else:
            print('  -    no resnet_data yet')
            row += ['-'] * 7
        # ---- ResNet predictions
        for s in ('val', 'test'):
            pp = d / 'resnet' / f'{s}_predictions.csv'
            if pp.is_file():
                P = read_csv(pp)
                got = {stem(r['image']) for r in P}
                lab_ok = all(str(int(float(r['true_label']))) == meta_map[stem(r['image'])][1]
                             for r in P if stem(r['image']) in meta_map)
                check(got == keys[s] and len(P) == len(keys[s]) and lab_ok,
                      f'ResNet {s} predictions = the {len(keys[s])} metadata {s} patches, same labels ({len(P)} rows)')
        # ---- nnU-Net
        raw = d / 'nnUNet' / 'raw' / D
        mp = raw / 'case_mapping.csv'
        if mp.is_file():
            M = read_csv(mp)
            realM = [r for r in M if str(r['augmented']) in ('0', 'False')]
            augM = [r for r in M if str(r['augmented']) not in ('0', 'False')]
            got = {stem(r['image']): r['split'] for r in realM}
            check(got == nn_real and len(realM) == len(nn_real),
                  f'nnU-Net real cases = metadata erythema-with-mask patches, same split ({len(realM)})')
            check(all(r['split'] == 'train' for r in augM), f'nnU-Net synthetic cases ({len(augM)}) all in train')
            ids = {s: {r['case_id'] for r in M if r['split'] == s} for s in SPLITS}
            sf = raw / 'splits_final_fold0.json'
            if check(sf.is_file(), 'raw splits_final_fold0.json exists'):
                S = json.loads(sf.read_text())
                check(len(S) == 1 and set(S[0]['train']) == ids['train'] and set(S[0]['val']) == ids['val'],
                      f'raw split file = mapping train {len(ids["train"])} / val {len(ids["val"])}')
                pre = d / 'nnUNet' / 'preprocessed' / D / 'splits_final.json'
                if pre.is_file():
                    check(json.loads(pre.read_text()) == S, 'split file nnU-Net reads (preprocessed/splits_final.json) = raw split file')
                else:
                    print('  -    no preprocessed/splits_final.json yet (copied by lib.sh before training)')
            n_tr = len(list((raw / 'imagesTr').glob('*_0000.png')))
            n_lb = len(list((raw / 'labelsTr').glob('*.png')))
            n_ts = len(list((raw / 'imagesTs').glob('*_0000.png')))
            check(n_tr == n_lb == len(ids['train']) + len(ids['val']) and n_ts == len(ids['test']),
                  f'nnU-Net files: imagesTr {n_tr}, labelsTr {n_lb}, imagesTs {n_ts}')
            logs = sorted((d / 'nnUNet' / 'results' / D).glob('*/fold_0/training_log_*.txt'))
            seen = []
            for lg in logs:
                txt = lg.read_text(errors='replace')
                seen += re.findall(r'This split has (\d+) training and (\d+) validation cases', txt)
                if 'Using splits from existing split file' not in txt and 'This split has' in txt:
                    fail(f'{lg.name}: nnU-Net did not report using the existing split file')
            if seen:
                check(all((int(t), int(v)) == (len(ids['train']), len(ids['val'])) for t, v in seen),
                      f'nnU-Net training log: {sorted(set(seen))} training/validation cases, as in the split file')
            else:
                print('  -    no nnU-Net training log yet')
            dj = d / 'dice.json'
            if dj.is_file():
                got = {e['case_id'] for e in json.loads(dj.read_text())['per_patch']}
                check(got == ids['test'], f'Dice computed on exactly the {len(ids["test"])} test cases ({len(got)})')
            row += [f'{len(ids["train"]) - len(augM)}+{len(augM)}', len(ids['val']), len(ids['test'])]
        else:
            print('  -    no nnU-Net dataset yet')
            row += ['-'] * 3
        out.append(row)
    print('\n  Counts per arm (H = healthy, E = erythema; nnU-Net train = real + synthetic)')
    table(['arm', 'train H', 'train E', 'synthetic', 'val H', 'val E', 'test H', 'test E',
           'nnU train', 'nnU val', 'nnU test'], out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--metadata', help='default ROOT/XXXX-34')
    ap.add_argument('--unlabeled', default='/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_unlabelled_patches')
    ap.add_argument('--out', nargs='*', default=[f'{FINAL}/gvhd_augmentation', f'{FINAL}/gvhd_blend'],
                    help='study output dirs whose arms are checked')
    ap.add_argument('--scci_dir', default=SCCI, help='gvhd_train.csv, gvhd_train_rel.csv, gvhd_aug20_rel.csv')
    ap.add_argument('--scci_latents', default=f'{SCCI_EXP}/gvhd_latents/latents')
    ap.add_argument('--compare', nargs='*', default=[str(Path(__file__).resolve().parents[1] / 'try7' / 'XXXX-34')],
                    help="metadata copies to compare with the GVHD metadata (default: the repo's try7/XXXX-34)")
    ap.add_argument('--no_files', action='store_true', help='skip the image/mask existence check')
    a = ap.parse_args()
    a.metadata = a.metadata or f'{a.root}/XXXX-34'

    for c in a.compare:
        compare(a.metadata, c)
    meta = labeled(a)
    arm_dirs, seen = [], set()
    for o in a.out:
        if not Path(o).is_dir():
            print(f'\n(note: {o} not found, skipped)')
            continue
        for d in sorted(Path(o).iterdir()):
            if d.is_dir() and d.name not in ('logs', 'plans') and d.resolve() not in seen and \
                    any((d / f).exists() for f in ('generator.txt', 'resnet_data', 'nnUNet')):
                seen.add(d.resolve())
                arm_dirs.append((d.name, d.resolve()))
    min_skins, roots = generators(meta, a, arm_dirs)
    for r in roots or [a.unlabeled]:
        unlabeled(meta, r, min_skins)
    arms(meta, a, arm_dirs)
    print()
    if FAILS:
        print(f'{len(FAILS)} CHECK(S) FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        sys.exit(1)
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
