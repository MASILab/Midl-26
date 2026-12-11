import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import Model
from transplant import TRANSPLANT_COVERAGE
from utils import (Sets, collate_groups, seed_all, loss_terms,
                   unlabeled_loss_terms, evaluate, evaluate_unlabeled,
                   save_visual, save_swap_visual, save_pigswap_visual,
                   collect_latents, fit_leakage_probe, pca_separation,
                   make_flat_eval_dataset, load_checkpoint_compatible,
                   UnlabeledPatches, split_index, plot_disease_embedding,
                   zd_intervention_probe, transplant_loss)


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True)
    p.add_argument('--out', default='/XXXX-31/XXXX-11/XXXX-1/oct_NIH/cvae_exp')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--set_size', type=int, default=8)
    p.add_argument('--batch_sets', type=int, default=16)
    p.add_argument('--eval_batch', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--pig_tolerance', type=float, default=0.003)
    p.add_argument('--dcon_tolerance', type=float, default=0.03,
                   help='early-stopping plateau tolerance on validation dcon '
                        'loss (NOT the SupCon coverage window; that is '
                        '--dcon_coverage_tol)')
    # architecture
    p.add_argument('--skin_dim', type=int, default=2)
    p.add_argument('--skin_hw', type=int, default=64)
    p.add_argument('--skin_upsample_hw', type=int, default=None)
    p.add_argument('--disease_mode', choices=['vector', 'map'], default='map')
    p.add_argument('--disease_dim', type=int, default=2)
    p.add_argument('--disease_hw', type=int, default=32)
    p.add_argument('--cond', choices=['film', 'concat'], default='film')
    p.add_argument('--decoder_width', type=int, default=64)
    p.add_argument('--pig_dim', type=int, default=16)
    p.add_argument('--decolour', choices=['rand', 'rmmd', 'gray', 'none'], default='gray')
    p.add_argument('--lesion_dropout_p', type=float, default=0)
    p.add_argument('--residual', choices=['clamp', 'bounded'], default='clamp')
    p.add_argument('--upsample', choices=['deconv', 'resize'], default=None,
                   help='decoder x2 upsampling. resize (default for new runs): bilinear '
                        'x2 + 3x3 conv, replicate padding in the full-res decoder. '
                        'deconv: 4x4 stride-2 transposed conv, as every run before this '
                        'flag (leaves a 4-px grid and a bright border in B, the gate and '
                        'the residual). Unset + --resume on an existing run: that run\'s '
                        'own setting is kept (runs from before the flag are deconv), '
                        'since the two do not share weights.')
    p.add_argument('--gate_recon_grad', type=float, default=1.0,
                   help='scale of the gradient the reconstruction losses (labeled, '
                        'unlabeled, transplant) send into the gate. 1 = as every run '
                        'before this flag: recon opens the gate wherever the residual '
                        'improves the image, so the disease residual also corrects '
                        'healthy texture and tone. 0 = the gate is trained only by the '
                        'gate/mask losses (healthy -> 0, lesion masks, transplant Dice); '
                        'recon still trains the residual delta and the baseline.')
    p.add_argument('--dis_up', choices=['bilinear', 'learned'], default='bilinear',
                   help='how Z_d reaches full resolution. bilinear (every run before this '
                        'flag): interpolated + 1x1 conv, so the disease code can only add '
                        'smooth maps (colour, shape) and the fine structure of the '
                        'residual comes from the texture features: a disease swap moves '
                        'redness, not lesion texture. learned: resize up-blocks, so Z_d '
                        'can draw lesion texture itself. Not compatible with checkpoints '
                        'of the other setting.')
    p.add_argument('--w_tcons', type=float, default=0.0,
                   help='texture consistency between two views (light '
                        'regularizer, not a research focus here)')
    p.add_argument('--tcons_view', choices=['global', 'lesion'], default='global')
    p.add_argument('--inject_ratio', type=float, default=0.0,
                   help='try10 lesion transplantation: target fraction of each '
                        'batch\'s healthy patches that get a real lesion from a '
                        'diseased patch of the same patient and body part in the '
                        'batch (masked, coverage %.2f-%.2f, passing the donor and '
                        'skin-colour checks in transplant.py), capped by how many '
                        'have such a donor; the realised rate is logged as '
                        'inj_rate. 0 = off.' % TRANSPLANT_COVERAGE)
    p.add_argument('--inject_start', type=int, default=0,
                   help='first epoch (0-based) with lesion transplantation')
    # labeled loss weights
    p.add_argument('--w_rec', type=float, default=1.0,
                   help='THE single reconstruction weight: 0.5*(L1+LPIPS) on '
                        'the full recon, plus '
                        'the baseline tone anchor (healthy L1+LPIPS, '
                        'diseased (1-gate)-weighted L1). Replaces w_base.')
    p.add_argument('--w_inj', type=float, default=1.0,
                   help='weight of the whole transplantation loss')
    p.add_argument('--w_dcon', type=float, default=0.45)
    p.add_argument('--w_pig', type=float, default=0.3)
    p.add_argument('--w_tone', type=float, default=0.0)
    p.add_argument('--w_gate', type=float, default=1.0)
    p.add_argument('--gate_dice_mix', type=float, default=0.0)
    p.add_argument('--gate_fn_weight', type=float, default=0.5)
    p.add_argument('--inj_swap', action='store_true',
                   help='transplant term: replace 0.5*(L1+LPIPS)(X_hat(x\'), x\') with the '
                        'supervised DISEASE SWAP 0.5*(L1+LPIPS)(compose(x_h, head(h(T_h,P_h), '
                        'Z_d(x\'))), x\'): the transplant is a ground-truth swap. Only this '
                        'term trains Z_d on appearance; keep Z_d detached elsewhere (no '
                        '--no_detach_mu). Same number of loss terms (utils._supervised_swap)')
    p.add_argument('--zd_gate_grad', type=float, default=0.0,
                   help='scale of the gradient the gate loss sends into the disease '
                        'code Z_d, on MASKED DISEASED patches and (with transplants on) '
                        'on the transplant mask Dice (0 = Z_d fully detached from the '
                        'decoder, as in try9). Recon, the rest of the transplant loss '
                        'and the unlabeled branch stay detached. Use instead of '
                        '--no_detach_mu.')
    p.add_argument('--max_bad_steps', type=int, default=50)
    # ALLOW RECON GRADIETNS TO FLOW TO DISEASE 
    p.add_argument('--no_detach_mu', action='store_true',
                help='feed mu to the decoder WITHOUT detach: reconstruction, '
                    'gate, transplant and unlabeled losses all train the '
                    'disease encoder (default: detached, as in try9)')
    # disease-contrastive geometry knobs (unchanged from try8)
    p.add_argument('--dcon_coverage_tol', type=float, default=0.20)
    p.add_argument('--dcon_min_coverage', type=float, default=0.2)
    p.add_argument('--dcon_target', choices=['map', 'dense', 'pooled'], default='dense')
    p.add_argument('--dcon_tokens', type=int, default=16)
    p.add_argument('--dcon_desc', choices=['mean', 'meanstd'], default='meanstd')
    # semi-supervised
    p.add_argument('--unlabeled_root', type=str, default=None)
    p.add_argument('--w_unsup', type=float, default=1)
    p.add_argument('--unsup_ramp', type=int, default=10)
    p.add_argument('--unlab_ratio', type=int, default=2)
    p.add_argument('--unlab_min_skin', type=float, default=0.8)
    p.add_argument('--unlab_eval_batches', type=int, default=50)
    p.add_argument('--init_from', type=str, default=None)
    p.add_argument('--resume', action='store_true',
                   help='continue training from the latest-epoch checkpoint '
                        '(highest stored epoch among *.pt files in --out). '
                        'Loads weights and resumes the epoch counter; '
                        'optimizer state is not restored (not saved in ckpts).')
    return p


def resolve_upsample(requested, resume_dir):
    """--upsample for this run. New runs: 'resize' unless asked otherwise. Resuming:
    the setting the run's checkpoints were trained with (checkpoints from before the
    flag existed are 'deconv'), because the two layouts do not share weights."""
    found = None
    if resume_dir is not None:
        for p in sorted(resume_dir.glob('*.pt'), key=lambda q: q.name != 'last.pt'):
            try:
                ck = torch.load(p, map_location='cpu', weights_only=False)
            except Exception:
                continue
            args = ck.get('args', {}) if isinstance(ck, dict) else {}
            args = args if isinstance(args, dict) else vars(args)
            found = (args.get('upsample') or 'deconv', p.name)
            break
    if found is None:
        up = requested or 'resize'
        print(f'[upsample] {up}', flush=True)
        return up
    up, name = found
    if requested is not None and requested != up:
        raise SystemExit(
            f'[upsample] --upsample {requested}, but {resume_dir / name} was trained with '
            f'{up}; the weights do not fit. Use a new --out for a {requested} run, or '
            f'drop --upsample to continue this one.')
    note = (' (run from before --upsample; use a new --out to train it with resize)'
            if up == 'deconv' else '')
    print(f'[upsample] {up}, kept from {name}{note}', flush=True)
    return up


def main():
    a = build_argparser().parse_args()
    if not 0 <= a.inject_ratio <= 1:
        raise ValueError('--inject_ratio must be in [0, 1]')
    if a.inj_swap and (a.w_inj <= 0 or a.inject_ratio <= 0):
        raise ValueError('--inj_swap needs transplants on (--w_inj > 0, --inject_ratio > 0)')
    if a.inj_swap and a.no_detach_mu:
        print('[warn] --inj_swap with --no_detach_mu: every reconstruction loss also '
              'trains Z_d, which the swap term is meant to avoid', flush=True)

    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    a.upsample = resolve_upsample(a.upsample, out if a.resume else None)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))

    datasets = {s: Sets(a.data_root, s, a.set_size, a.size, a.seed)
                for s in ('train', 'val', 'test')}
    pats = {s: {r['patient_id'] for rows in ds.groups.values() for r in rows}
            for s, ds in datasets.items()}
    for s, t in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert pats[s].isdisjoint(pats[t]), f'Patient leakage: {s} and {t}'

    train = DataLoader(datasets['train'], batch_size=a.batch_sets, shuffle=True,
                       num_workers=a.workers, collate_fn=collate_groups)
    val = DataLoader(datasets['val'], batch_size=a.eval_batch, shuffle=False,
                     num_workers=a.workers)
    test = DataLoader(datasets['test'], batch_size=a.eval_batch, shuffle=False,
                      num_workers=a.workers)
    train_eval = DataLoader(
        make_flat_eval_dataset(a.data_root, 'train', a.set_size, a.size, a.seed),
        batch_size=a.eval_batch, shuffle=False, num_workers=a.workers)

    use_unlab = a.unlabeled_root is not None and a.w_unsup > 0
    unlab_loader = unlab_val = unlab_test = None
    if use_unlab:
        lab_idx = split_index(a.data_root)
        unlab_idx = split_index(a.unlabeled_root)
        assert unlab_idx['train']['patients'].isdisjoint(
            unlab_idx['val']['patients'] | unlab_idx['test']['patients']), \
            'unlabeled train/val-test patient overlap'
        excl_tr_p = lab_idx['val']['patients'] | lab_idx['test']['patients']
        excl_tr_f = lab_idx['val']['photos'] | lab_idx['test']['photos']
        unlab_train_ds = UnlabeledPatches(
            a.unlabeled_root, 'train', a.size, min_skin=a.unlab_min_skin,
            exclude_patients=excl_tr_p, exclude_photos=excl_tr_f)
        excl_ev_p = lab_idx['train']['patients']
        excl_ev_f = lab_idx['train']['photos']
        unlab_val_ds = UnlabeledPatches(
            a.unlabeled_root, 'val', a.size, min_skin=a.unlab_min_skin,
            exclude_patients=excl_ev_p, exclude_photos=excl_ev_f)
        unlab_test_ds = UnlabeledPatches(
            a.unlabeled_root, 'test', a.size, min_skin=a.unlab_min_skin,
            exclude_patients=excl_ev_p, exclude_photos=excl_ev_f)

        unlab_bs = a.batch_sets * a.set_size
        unlab_loader = DataLoader(unlab_train_ds, batch_size=unlab_bs,
                                  shuffle=True, num_workers=a.workers,
                                  drop_last=True)
        unlab_val = DataLoader(unlab_val_ds, batch_size=a.eval_batch,
                               shuffle=False, num_workers=a.workers)
        unlab_test = DataLoader(unlab_test_ds, batch_size=a.eval_batch,
                                shuffle=False, num_workers=a.workers)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model(size=a.size, skin_dim=a.skin_dim, skin_hw=a.skin_hw,
                  disease_mode=a.disease_mode, disease_dim=a.disease_dim,
                  disease_hw=a.disease_hw, cond=a.cond,
                  skin_upsample_hw=a.skin_upsample_hw,
                  decoder_width=a.decoder_width,
                  pig_dim=a.pig_dim, decolour=a.decolour,
                  lesion_dropout_p=a.lesion_dropout_p,
                  residual=a.residual, tcons_view=a.tcons_view, detach_mu=not a.no_detach_mu,
                  upsample=a.upsample, gate_recon_grad=a.gate_recon_grad,
                  dis_up=a.dis_up).to(device)
    if a.w_tcons > 0 and a.decolour == 'none':
        raise ValueError('--w_tcons needs a decolourizer (rand|rmmd|gray)')
    if a.w_tcons > 0 and a.decolour == 'gray' and a.tcons_view == 'global':
        print('[warn] --decolour gray + tcons_view global: both views identical, '
              'texture consistency is inactive')
    if a.init_from:
        load_checkpoint_compatible(model, a.init_from, device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    start_epoch = 0
    best_pig, best_dcon, best_auroc = float('inf'), float('inf'), -1.0
    bad_epochs, history, stopped = 0, [], False
    last_path = out / 'last.pt'
    if a.resume and last_path.exists():
        # Full-state resume (written every epoch): weights, optimizer, the
        # best-so-far trackers and early-stopping counter, so a resumed run
        # doesn't overwrite best_*.pt with a worse epoch.
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        if ckpt.get('opt') is not None:
            opt.load_state_dict(ckpt['opt'])
        start_epoch = ckpt['epoch']
        best_pig, best_dcon = ckpt['best_pig'], ckpt['best_dcon']
        best_auroc, bad_epochs = ckpt['best_auroc'], ckpt['bad_epochs']
        history, stopped = ckpt.get('history', []), ckpt.get('stopped', False)
        print(f'[resume] last.pt @ epoch {start_epoch} (optimizer + best '
              f'trackers restored){" -- already early-stopped" if stopped else ""}; '
              f'continuing to {a.epochs}', flush=True)
    elif a.resume:
        print('[resume] no last.pt; falling back to the highest-epoch best_*.pt '
              '(optimizer and best trackers NOT restored)', flush=True)
        cands = []
        for p in out.glob('*.pt'):
            try:
                ep = torch.load(p, map_location='cpu',
                                weights_only=False).get('epoch', 0)
            except Exception:
                continue
            cands.append((ep, p))
        if cands:
            start_epoch, latest = max(cands, key=lambda t: t[0])
            ckpt = torch.load(latest, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            print(f'[resume] {latest.name} @ epoch {start_epoch}; '
                  f'continuing to {a.epochs}', flush=True)
        else:
            print('[resume] no *.pt in --out; starting from scratch', flush=True)

    tb = SummaryWriter(log_dir=str(out / 'tensorboard'))
    unlab_iter = iter(unlab_loader) if use_unlab else None

    def next_unlab():
        nonlocal unlab_iter
        try:
            return next(unlab_iter)
        except StopIteration:
            unlab_iter = iter(unlab_loader)
            return next(unlab_iter)

    bad_steps = {'consecutive': 0, 'total': 0}

    def safe_step(loss, parts, tag):
        if not torch.isfinite(loss):
            bad = {k: v.detach().item()
                   for k, v in parts.items()
                   if not torch.isfinite(v).all().item()}
            print(f'[nan-guard] {tag}: non-finite loss, skipped step. '
                  f'bad terms: {bad}', flush=True)
            opt.zero_grad(set_to_none=True)
            ok = False
        else:
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            ok = bool(torch.isfinite(gnorm))
            if ok:
                opt.step()
            else:
                print(f'[nan-guard] {tag}: non-finite grad norm, skipped step',
                      flush=True)
                opt.zero_grad(set_to_none=True)
        if ok:
            bad_steps['consecutive'] = 0
        else:
            bad_steps['consecutive'] += 1
            bad_steps['total'] += 1
            if bad_steps['consecutive'] >= a.max_bad_steps:
                raise RuntimeError(f'{a.max_bad_steps} consecutive non-finite '
                                   f'steps; training diverged')
        return ok

    for epoch in range(start_epoch, 0 if stopped else a.epochs):
        datasets['train'].set_epoch(epoch)
        model.train()
        sums, nb, unb = defaultdict(float), 0, 0
        ramp = 1.0 if a.unsup_ramp <= 0 else min(1.0, (epoch + 1) / a.unsup_ramp)

        for x, y, cov, masks, set_ids, patient_ids, ita in train:
            x, y = x.to(device), y.to(device)
            cov, masks = cov.to(device), masks.to(device)
            set_ids, patient_ids = set_ids.to(device), patient_ids.to(device)
            opt.zero_grad(set_to_none=True)
            zd_sel = ((y > 0.5) & torch.isfinite(masks).flatten(1).all(1)
                      if a.zd_gate_grad > 0 else None)
            o = model(x, masks=masks, tex_pair=a.w_tcons > 0,
                      zd_grad=zd_sel, zd_grad_scale=a.zd_gate_grad)
            total, parts = loss_terms(o, x, y, cov, masks, set_ids,
                                      patient_ids, a)
            if a.w_inj > 0 and a.inject_ratio > 0 and epoch >= a.inject_start:
                inj, inj_parts = transplant_loss(model, o, x, y, masks, set_ids,
                                                 a.inject_ratio,
                                                 fn_weight=a.gate_fn_weight,
                                                 zd_grad_scale=a.zd_gate_grad,
                                                 swap='loss' if a.inj_swap else 'off')
                total = total + a.w_inj * inj
                parts.update(inj_parts)
            if not safe_step(total, parts, f'epoch {epoch+1} labeled'):
                # Skipped step (no backward): free its graph now, or it stays alive
                # through the next forward and the two together run out of memory.
                o = total = parts = inj = inj_parts = None
                continue
            sums['total'] += total.item()
            for k, v in parts.items():
                sums[k] += v.item()
            nb += 1

            if use_unlab:
                for _ in range(a.unlab_ratio):
                    xu = next_unlab()[0].to(device)
                    opt.zero_grad(set_to_none=True)
                    ou = model(xu, masks=None, tex_pair=a.w_tcons > 0)
                    utotal, uparts = unlabeled_loss_terms(ou, xu, a)
                    utotal = a.w_unsup * ramp * utotal
                    if not safe_step(utotal, uparts, f'epoch {epoch+1} unlabeled'):
                        ou = utotal = uparts = None      # free the skipped step's graph
                        continue
                    sums['u_total'] += utotal.item()
                    for k, v in uparts.items():
                        sums[k] += v.item()
                    unb += 1

        train_losses = {k: v / (unb if k.startswith('u_') else nb)
                        for k, v in sums.items()}
        train_losses['unsup_ramp'] = ramp
        train_losses['skipped_steps_total'] = bad_steps['total']

        metrics, val_losses = evaluate(model, val, device, a)
        u_metrics = (evaluate_unlabeled(model, unlab_val, device,
                                        max_batches=a.unlab_eval_batches)
                     if use_unlab else
                     {'u_n': 0, 'u_mae': None, 'u_psnr': None,
                      'u_lap_ratio': None, 'u_grad_sim': None,
                      'u_change_mean': None})
        history.append({'epoch': epoch + 1, **train_losses, **metrics,
                        **u_metrics,
                        **{f'val_{k}': v for k, v in val_losses.items()}})
        print(f"epoch {epoch+1:03d} train={train_losses['total']:.4f} "
              f"val={val_losses['total']:.4f} psnr={metrics['psnr']:.2f} "
              f"u_psnr={u_metrics['u_psnr']} u_change={u_metrics['u_change_mean']} "
              f"loc={metrics['localization_ratio']} dice={metrics['gate_dice']} "
              f"usage={metrics['disease_usage']:.4f} "
              f"lap={metrics['lap_ratio']:.3f} AUROC={metrics['disease_auroc']} "
              f"cls={val_losses.get('cls')} "
              f"rec_lpips={val_losses.get('rec_lpips')} "
              f"inj_lpips={val_losses.get('inj_base_lpips')} "
              f"inj_dice={val_losses.get('inj_dice')} "
              f"inj_rate={train_losses.get('inj_rate')} "
              f"pig_con={val_losses.get('pig_con')} "
              f"swap_lpips={val_losses.get('inj_swap_lpips')}",
              flush=True)

        for k, v in train_losses.items():
            tb.add_scalar(f'Loss/train/{k}', v, epoch + 1)
        for k, v in val_losses.items():
            if v is not None and math.isfinite(float(v)):
                tb.add_scalar(f'Loss/val/{k}', float(v), epoch + 1)
        for src, d in [('Validation', metrics), ('UnlabeledVal', u_metrics)]:
            for k, v in d.items():
                if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
                    tb.add_scalar(f'{src}/{k}', float(v), epoch + 1)

        # ----- checkpoint selection ---------------------------------------
        pig_val = val_losses['pig_con']
        dcon_val = val_losses['dcon']
        if not math.isfinite(pig_val) or not math.isfinite(dcon_val):
            raise ValueError('Non-finite validation contrastive loss')
        if pig_val < best_pig:
            best_pig = pig_val
            torch.save({'model': model.state_dict(), 'epoch': epoch + 1,
                        'args': vars(a)}, out / 'best_pig.pt')
        if dcon_val < best_dcon:
            best_dcon = dcon_val
            torch.save({'model': model.state_dict(), 'epoch': epoch + 1,
                        'args': vars(a)}, out / 'best_dcon.pt')
        auroc_val = metrics['disease_auroc']
        if auroc_val is not None and auroc_val > best_auroc:
            best_auroc = auroc_val
            torch.save({'model': model.state_dict(), 'epoch': epoch + 1,
                        'args': vars(a)}, out / 'best_auroc.pt')
        pig_degraded = pig_val > best_pig + a.pig_tolerance
        dcon_degraded = dcon_val > best_dcon + a.dcon_tolerance
        bad_epochs = bad_epochs + 1 if pig_degraded and dcon_degraded else 0

        with (out / 'history.csv').open('w', newline='') as f:
            fields = list(dict.fromkeys(k for h in history for k in h))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(history)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            save_visual(model, val, device, out / f'viz_{epoch+1:03d}.png')
            save_swap_visual(model, val, device, out / f'swap_{epoch+1:03d}.png')
            save_pigswap_visual(model, val, device, out / f'pigswap_{epoch+1:03d}.png')
            plot_disease_embedding(model, val, device, out / f'zdemb_{epoch+1:03d}.png')
            if use_unlab:
                save_visual(model, unlab_val, device, out / f'uviz_{epoch+1:03d}.png')
        stopped = bad_epochs >= a.patience
        # Written to a temp file then renamed, so a disconnect mid-save
        # (Colab / Drive) never leaves a truncated last.pt.
        tmp = out / 'last.pt.tmp'
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                    'epoch': epoch + 1, 'args': vars(a),
                    'best_pig': best_pig, 'best_dcon': best_dcon,
                    'best_auroc': best_auroc, 'bad_epochs': bad_epochs,
                    'history': history, 'stopped': stopped}, tmp)
        os.replace(tmp, last_path)
        if stopped:
            print(f'EARLY STOPPING epoch {epoch+1}, best_pig={best_pig:.4f}, '
                  f'best_dcon={best_dcon:.4f}, best_auroc={best_auroc:.4f}')
            break

    # ----- final evaluation ------------------------------------------------ #
    result = {}
    for ckpt_name, tag in [('best_pig.pt', 'at_best_pig'),
                           ('best_dcon.pt', 'at_best_dcon'),
                           ('best_auroc.pt', 'at_best_auroc')]:
        ckpt_path = out / ckpt_name
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        result[tag] = {'epoch': ckpt['epoch']}
        for split, dl in [('val', val), ('test', test)]:
            metrics, _ = evaluate(model, dl, device, a)
            result[tag][split] = metrics
        if use_unlab:
            result[tag]['unlabeled_val'] = evaluate_unlabeled(model, unlab_val, device)
            result[tag]['unlabeled_test'] = evaluate_unlabeled(model, unlab_test, device)
        result[tag]['zd_intervention_val'] = zd_intervention_probe(model, val, device)
        save_visual(model, val, device, out / f'{tag}_val_examples.png')
        save_swap_visual(model, val, device, out / f'{tag}_val_swap.png')
        save_pigswap_visual(model, val, device, out / f'{tag}_val_pigswap.png')
        if use_unlab:
            save_visual(model, unlab_val, device, out / f'{tag}_unlab_examples.png')

    # leakage probes (unchanged protocol)
    ref = out / 'best_auroc.pt' if (out / 'best_auroc.pt').exists() else out / 'best_dcon.pt'
    ckpt = torch.load(ref, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    tr_s, tr_p, tr_d, tr_y = collect_latents(model, train_eval, device)
    va_s, va_p, va_d, va_y = collect_latents(model, val, device)
    te_s, te_p, te_d, te_y = collect_latents(model, test, device)
    result['leakage'] = {
        'checkpoint_used': str(ref),
        'texture_probe_auroc_val': fit_leakage_probe(tr_s, tr_y, va_s, va_y),
        'texture_probe_auroc_test': fit_leakage_probe(tr_s, tr_y, te_s, te_y),
        'pig_probe_auroc_val': fit_leakage_probe(tr_p, tr_y, va_p, va_y),
        'pig_probe_auroc_test': fit_leakage_probe(tr_p, tr_y, te_p, te_y),
        'disease_probe_auroc_val': fit_leakage_probe(tr_d, tr_y, va_d, va_y),
        'disease_probe_auroc_test': fit_leakage_probe(tr_d, tr_y, te_d, te_y),
        'pca_texture_separation_val': pca_separation(va_s, va_y),
        'pca_pig_separation_val': pca_separation(va_p, va_y),
        'pca_disease_separation_val': pca_separation(va_d, va_y),
    }
    tb.flush(); tb.close()
    (out / 'metrics.json').write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()