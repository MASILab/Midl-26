#!/usr/bin/env python3
"""Filter an existing run's manifest to a subset of pair_ids, for apples-to-apples eval.

The patch files themselves do not change when we drop overlapping patches, so a run
that was already computed over the full test set (try7, try7_base, LaMa patch-level)
needs no re-running -- only its manifest restricted to the non-overlapping pair_ids.

Writes <out>/config.json (copied from the source) and <out>/manifest.csv (filtered),
and symlinks the source's output subdirectories so the pseudo-healthy PNGs resolve
without copying. The resulting dir plugs straight into compare_runs.py --run.

Usage:
    python filter_manifest.py \
        --src /workspace-2/experiments/try7_pigrec \
        --pair-ids /workspace-global/dataset/hands_nooverlap_test/pair_ids.txt \
        --out /workspace-global/experiments/try7_pigrec_nooverlap
"""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', type=Path, required=True,
                   help='Existing run dir with config.json + manifest.csv')
    p.add_argument('--pair-ids', type=Path, required=True,
                   help='Text file, one kept pair_id per line')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()

    src, out = a.src.resolve(), a.out.resolve()
    keep = {ln.strip() for ln in a.pair_ids.read_text().splitlines() if ln.strip()}
    out.mkdir(parents=True, exist_ok=True)

    cfg = src / 'config.json'
    if cfg.is_file():
        (out / 'config.json').write_text(cfg.read_text())

    with (src / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if 'pair_id' not in (fieldnames or []):
            raise SystemExit(f'{src}/manifest.csv has no pair_id column')
        rows = [r for r in reader if r['pair_id'] in keep]

    with (out / 'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Symlink output subdirs so pseudo-healthy PNGs resolve without copying.
    for d in src.iterdir():
        if d.is_dir() and d.name != '__pycache__':
            link = out / d.name
            if not link.exists():
                link.symlink_to(d.resolve())

    matched = {r['pair_id'] for r in rows}
    print(f'{src.name}: kept {len(rows)} rows ({len(matched)} unique pair_ids) '
          f'of {len(keep)} requested')
    missing = keep - matched
    if missing:
        print(f'  {len(missing)} requested pair_ids absent from this manifest '
              f'(e.g. {sorted(missing)[:3]})')


if __name__ == '__main__':
    main()
