#!/usr/bin/env python3
"""Create side-by-side whole-hand preview contact sheets from build_whole_images.py output."""
import argparse
import csv
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, help='Preview folder (default: DATA_ROOT/previews)')
    p.add_argument('--n', type=int, default=12)
    p.add_argument('--columns', type=int, default=2)
    p.add_argument('--tile-width', type=int, default=420)
    p.add_argument('--only-diseased', action='store_true')
    args = p.parse_args()
    if min(args.n, args.columns, args.tile_width) <= 0:
        p.error('n, columns and tile-width must be positive')
    root = args.data_root.resolve()
    out = (args.out or root / 'previews').resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (root / 'XXXX-34').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if args.only_diseased:
        rows = [r for r in rows if int(r['label']) == 1]
    rows = rows[:args.n]
    if not rows:
        raise ValueError('No images selected')
    margin, caption = 12, 36
    tile_w = args.tile_width
    tile_h = int(tile_w * 0.82)
    panel_w = tile_w * 3 + margin * 4
    panel_h = tile_h + caption + margin * 2
    nrows = (len(rows) + args.columns - 1) // args.columns
    sheet = Image.new('RGB', (panel_w * args.columns, panel_h * nrows), 'white')
    draw = ImageDraw.Draw(sheet)
    for idx, r in enumerate(rows):
        x0 = (idx % args.columns) * panel_w
        y0 = (idx // args.columns) * panel_h
        for j, (field, title) in enumerate((('healthy_image', 'Full BioSkin healthy'),
                                             ('image', 'With synthetic lesions'), ('mask', 'Lesion mask'))):
            path = root / r[field]
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
                bg = Image.new('RGB', (tile_w, tile_h), '#eaeaea')
                bg.paste(im, ((tile_w-im.width)//2, (tile_h-im.height)//2))
            xx = x0 + margin + j * (tile_w + margin)
            sheet.paste(bg, (xx, y0 + margin + caption))
            draw.text((xx + 4, y0 + margin + 4), title, fill='black')
        draw.text((x0 + margin, y0 + panel_h - 14),
                  f"{Path(r['source_photo']).name} | {r['split']} | lesions: {r['diseased_patches']}", fill='black')
    destination = out / 'contact_sheet.jpg'
    sheet.save(destination, quality=92)
    print(f'Wrote {destination}')


if __name__ == '__main__':
    main()
