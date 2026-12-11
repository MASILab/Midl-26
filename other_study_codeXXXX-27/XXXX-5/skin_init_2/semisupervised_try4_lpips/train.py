import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import Model
from utils import (Sets, collate_groups, seed_all, loss_terms,
                   unlabeled_loss_terms, evaluate, evaluate_unlabeled,
                   save_visual, save_swap_visual, save_pigswap_visual,
                   collect_latents, fit_leakage_probe, pca_separation,
                   make_flat_eval_dataset, load_checkpoint_compatible,
                   photometric_jitter, UnlabeledPatches, split_index)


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
    p.add_argument('--auc_tolerance', type=float, default=0.03)
    p.add_argument('--psnr_tolerance', type=float, default=0.2)
    # architecture
    p.add_argument('--skin_dim', type=int, default=2)
    p.add_argument('--skin_hw', type=int, default=64)
    p.add_argument('--skin_upsample_hw', type=int, default=None)
    p.add_argument('--disease_mode', choices=['vector', 'map'], default='map')
    p.add_argument('--disease_dim', type=int, default=2)
    p.add_argument('--disease_hw', type=int, default=32)
    p.add_argument('--cond', choices=['film', 'concat'], default='film')
    p.add_argument('--ortho_dim', type=int, default=16)
    p.add_argument('--decoder_width', type=int, default=64)
    p.add_argument('--skin_contrast_norm', choices=['none', 'instance'], default='none')
    p.add_argument('--pig_dim', type=int, default=16)
    p.add_argument('--decolour', choices=['rand', 'gray', 'none'], default='gray')
    p.add_argument('--lesion_dropout_p', type=float, default=0.1)
    p.add_argument('--pig_positives', choices=['healthy', 'any'], default='healthy')
    # labeled loss weights
    p.add_argument('--w_rec', type=float, default=1.0)
    p.add_argument('--w_dcon', type=float, default=0.45)
    p.add_argument('--w_con', type=float, default=0.0)
    p.add_argument('--w_pig', type=float, default=0.2)
    p.add_argument('--w_ita', type=float, default=0.1)
    p.add_argument('--w_piginv', type=float, default=0.05)
    p.add_argument('--w_kl', type=float, default=0.0)
    p.add_argument('--w_base', type=float, default=0.5)
    p.add_argument('--w_gate', type=float, default=0.6)
    p.add_argument('--w_sparse', type=float, default=0.5)
    p.add_argument('--w_tone', type=float, default=0.1)
    p.add_argument('--w_orth', type=float, default=0.0)
    # ----- semi-supervised (NEW) -----
    p.add_argument('--unlabeled_root', type=str, default=None,
                   help='unlabeled dataset; omit for fully-supervised run')
    p.add_argument('--w_unsup', type=float, default=1,
                   help='global weight on unlabeled losses (after ramp)')
    p.add_argument('--unsup_ramp', type=int, default=10,
                   help='epochs to linearly ramp w_unsup from 0 (Laine&Aila)')
    p.add_argument('--unlab_ratio', type=int, default=1,
                   help='unlabeled steps per labeled step')
    p.add_argument('--w_sparse_unlab', type=float, default=0.05,
                   help='gate sparsity on unlabeled batches (H2); too high '
                        'pushes pathology into B -- see experiment E2')
    p.add_argument('--unlab_min_skin', type=float, default=0.8)
    p.add_argument('--unlab_eval_batches', type=int, default=50)
    # optional FixMatch-style pseudo-healthy (off by default)
    p.add_argument('--pseudo_thresh', type=float, default=0.0,
                   help='>0: unlabeled patches with p(disease) < thresh get '
                        'base + gate->0 losses as pseudo-healthy')
    p.add_argument('--pseudo_start', type=int, default=30,
                   help='epoch after which pseudo-healthy activates')
    p.add_argument('--init_from', type=str, default=None)
    return p


def main():
    a = build_argparser().parse_args()
    if a.w_orth > 0:
        print('[warn] w_orth > 0: known-unstable loss, kept for ablations only')

    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))

    # ----- labeled data (unchanged) -------------------------------------- #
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

    # ----- unlabeled data with cross-dataset patient/photo separation ----- #
    use_unlab = a.unlabeled_root is not None and a.w_unsup > 0
    unlab_loader = unlab_val = unlab_test = None
    if use_unlab:
        lab_idx = split_index(a.data_root)
        unlab_idx = split_index(a.unlabeled_root)
        # internal disjointness of the unlabeled splits
        assert unlab_idx['train']['patients'].isdisjoint(
            unlab_idx['val']['patients'] | unlab_idx['test']['patients']), \
            'unlabeled train/val-test patient overlap'
        # unlabeled TRAIN must not contain labeled val/test patients/photos
        excl_tr_p = lab_idx['val']['patients'] | lab_idx['test']['patients']
        excl_tr_f = lab_idx['val']['photos'] | lab_idx['test']['photos']
        unlab_train_ds = UnlabeledPatches(
            a.unlabeled_root, 'train', a.size, min_skin=a.unlab_min_skin,
            exclude_patients=excl_tr_p, exclude_photos=excl_tr_f)
        # unlabeled VAL/TEST must not contain labeled TRAIN patients/photos
        # (otherwise unlabeled fidelity metrics are inflated by memorization)
        excl_ev_p = lab_idx['train']['patients']
        excl_ev_f = lab_idx['train']['photos']
        unlab_val_ds = UnlabeledPatches(
            a.unlabeled_root, 'val', a.size, min_skin=a.unlab_min_skin,
            exclude_patients=excl_ev_p, exclude_photos=excl_ev_f)
        unlab_test_ds = UnlabeledPatches(
            a.unlabeled_root, 'test', a.size, min_skin=a.unlab_min_skin,
            exclude_patients=excl_ev_p, exclude_photos=excl_ev_f)

        unlab_bs = a.batch_sets * a.set_size   # match images-per-step of labeled
        unlab_loader = DataLoader(unlab_train_ds, batch_size=unlab_bs,
                                  shuffle=True, num_workers=a.workers,
                                  drop_last=True)
        unlab_val = DataLoader(unlab_val_ds, batch_size=a.eval_batch,
                               shuffle=False, num_workers=a.workers)
        unlab_test = DataLoader(unlab_test_ds, batch_size=a.eval_batch,
                                shuffle=False, num_workers=a.workers)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model(a.size, a.skin_dim, a.skin_hw, a.disease_mode,
                  a.disease_dim, a.disease_hw, a.cond, a.ortho_dim,
                  a.skin_upsample_hw, a.decoder_width,
                  pig_dim=a.pig_dim, decolour=a.decolour,
                  lesion_dropout_p=a.lesion_dropout_p).to(device)
    if a.init_from:
        load_checkpoint_compatible(model, a.init_from, device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    best_auc, best_psnr, best_dice = -1e9, -1e9, -1e9
    bad_epochs, history = 0, []
    tb = SummaryWriter(log_dir=str(out / 'tensorboard'))
    unlab_iter = iter(unlab_loader) if use_unlab else None

    def next_unlab():
        nonlocal unlab_iter
        try:
            return next(unlab_iter)
        except StopIteration:
            unlab_iter = iter(unlab_loader)
            return next(unlab_iter)

    for epoch in range(a.epochs):
        datasets['train'].set_epoch(epoch)
        model.train()
        sums, nb, unb = defaultdict(float), 0, 0
        pseudo_hits, pseudo_total = 0, 0
        ramp = 1.0 if a.unsup_ramp <= 0 else min(1.0, (epoch + 1) / a.unsup_ramp)

        for x, y, cov, masks, set_ids, patient_ids in train:
            # ---------------- labeled step (unchanged) ------------------- #
            x, y = x.to(device), y.to(device)
            cov, masks = cov.to(device), masks.to(device)
            set_ids, patient_ids = set_ids.to(device), patient_ids.to(device)
            opt.zero_grad(set_to_none=True)
            o = model(x, masks=masks, stochastic=True,
                      skin_contrast_norm=a.skin_contrast_norm)
            total, parts = loss_terms(o, x, y, cov, masks, set_ids, patient_ids, a)
            if a.w_piginv > 0:
                inv = F.mse_loss(o['pig'], model.encode_pig(photometric_jitter(x)))
                parts['pig_inv'] = inv
                total = total + a.w_piginv * inv
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sums['total'] += total.item()
            for k, v in parts.items():
                sums[k] += v.item()
            nb += 1

            # ---------------- unlabeled step(s) --------------------------- #
            if use_unlab:
                for _ in range(a.unlab_ratio):
                    xu = next_unlab()[0].to(device)
                    opt.zero_grad(set_to_none=True)
                    ou = model(xu, masks=None, stochastic=True)
                    utotal, uparts = unlabeled_loss_terms(ou, xu, a)
                    if a.w_piginv > 0:
                        uinv = F.mse_loss(ou['pig'],
                                          model.encode_pig(photometric_jitter(xu)))
                        uparts['u_pig_inv'] = uinv
                        utotal = utotal + a.w_piginv * uinv
                    # optional confidence-gated pseudo-healthy (FixMatch-style):
                    # a LOW disease probability -- never a missing label --
                    # licenses base/gate->0 supervision.
                    if a.pseudo_thresh > 0 and (epoch + 1) > a.pseudo_start:
                        with torch.no_grad():
                            ph = ou['logit'].sigmoid() < a.pseudo_thresh
                        pseudo_total += len(ph)
                        if ph.any():
                            pseudo_hits += int(ph.sum())
                            pb = F.l1_loss(ou['base'][ph], xu[ph])
                            sg = ou['seg'][ph]
                            pg = F.binary_cross_entropy_with_logits(
                                sg, torch.zeros_like(sg))
                            uparts['u_pseudo_base'] = pb
                            utotal = utotal + a.w_base * pb + a.w_gate * pg
                    utotal = a.w_unsup * ramp * utotal
                    utotal.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sums['u_total'] += utotal.item()
                    for k, v in uparts.items():
                        sums[k] += v.item()
                    unb += 1

        train_losses = {k: v / (unb if k.startswith('u_') else nb)
                        for k, v in sums.items()}
        train_losses['pseudo_frac'] = (pseudo_hits / pseudo_total
                                       if pseudo_total else 0.0)
        train_losses['unsup_ramp'] = ramp

        metrics, val_losses = evaluate(model, val, device, a)
        u_metrics = (evaluate_unlabeled(model, unlab_val, device,
                                        max_batches=a.unlab_eval_batches)
                     if use_unlab else
                     {'u_n': 0, 'u_mae': None, 'u_psnr': None,
                      'u_lap_ratio': None, 'u_grad_sim': None,
                      'u_gate_mean': None})
        history.append({'epoch': epoch + 1, **train_losses, **metrics,
                        **u_metrics,
                        **{f'val_{k}': v for k, v in val_losses.items()}})
        print(f"epoch {epoch+1:03d} train={train_losses['total']:.4f} "
              f"val={val_losses['total']:.4f} psnr={metrics['psnr']:.2f} "
              f"u_psnr={u_metrics['u_psnr']} u_gate={u_metrics['u_gate_mean']} "
              f"dice={metrics['gate_dice']} loc={metrics['localization_ratio']} "
              f"usage={metrics['disease_usage']:.4f} "
              f"lap={metrics['lap_ratio']:.3f} AUROC={metrics['disease_auroc']}",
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
        # best_auc / best_dice: labeled val only (disease must stay anchored
        # to real labels). best_psnr: mean of labeled + unlabeled val PSNR
        # (fidelity is the purpose of the unlabeled data).
        auc = metrics['disease_auroc'] if metrics['disease_auroc'] is not None else 0.0
        psnr_sel = (0.5 * (metrics['psnr'] + u_metrics['u_psnr'])
                    if use_unlab and u_metrics['u_psnr'] is not None
                    else metrics['psnr'])
        dice = metrics['gate_dice'] if metrics['gate_dice'] is not None else 0.0
        improved = False
        if auc > best_auc * (1 - a.auc_tolerance):
            if auc > best_auc:
                best_auc = auc
                torch.save({'model': model.state_dict(), 'epoch': epoch + 1,
                            'args': vars(a)}, out / 'best_auc.pt')
            improved = True
        if psnr_sel > best_psnr - a.psnr_tolerance:
            if psnr_sel > best_psnr:
                best_psnr = psnr_sel
                torch.save({'model': model.state_dict(), 'epoch': epoch + 1,
                            'args': vars(a)}, out / 'best_psnr.pt')
            improved = True
        if dice > best_dice - 0.02:
            if dice > best_dice:
                best_dice = dice
                torch.save({'model': model.state_dict(), 'epoch': epoch + 1,
                            'args': vars(a)}, out / 'best_dice.pt')
            improved = True
        bad_epochs = 0 if improved else bad_epochs + 1

        with (out / 'history.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=history[0].keys())
            w.writeheader(); w.writerows(history)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            save_visual(model, val, device, out / f'viz_{epoch+1:03d}.png')
            save_swap_visual(model, val, device, out / f'swap_{epoch+1:03d}.png')
            save_pigswap_visual(model, val, device, out / f'pigswap_{epoch+1:03d}.png')
            if use_unlab:
                save_visual(model, unlab_val, device, out / f'uviz_{epoch+1:03d}.png')
        if bad_epochs >= a.patience:
            print(f'EARLY STOPPING epoch {epoch+1}, best_auc={best_auc:.4f}, '
                  f'best_psnr={best_psnr:.2f}, best_dice={best_dice:.3f}')
            break

    # ----- final evaluation on both datasets ------------------------------- #
    result = {}
    for ckpt_name, tag in [('best_auc.pt', 'at_best_auc'),
                           ('best_psnr.pt', 'at_best_psnr'),
                           ('best_dice.pt', 'at_best_dice')]:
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
        save_visual(model, val, device, out / f'{tag}_val_examples.png')
        save_swap_visual(model, val, device, out / f'{tag}_val_swap.png')
        save_pigswap_visual(model, val, device, out / f'{tag}_val_pigswap.png')
        if use_unlab:
            save_visual(model, unlab_val, device, out / f'{tag}_unlab_examples.png')

    # leakage probes: LABELED data only (labels required), unchanged protocol
    ref = out / ('best_dice.pt' if (out / 'best_dice.pt').exists() else 'best_auc.pt')
    ckpt = torch.load(ref, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    tr_s, tr_p, tr_d, tr_y = collect_latents(model, train_eval, device)
    va_s, va_p, va_d, va_y = collect_latents(model, val, device)
    te_s, te_p, te_d, te_y = collect_latents(model, test, device)
    result['leakage'] = {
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