# Hands dataset: segmentation + inpainting (train from scratch)

Trains the two networks of the paper's pipeline on `hands_fake_disease`, driven
by its `XXXX-34`:

1. **MFSNet** — lesion **segmentor** (unchanged architecture), predicts the
   binary lesion mask `x_m`.
2. **FFC inpainter** — a LaMa-style Fourier-convolution ResNet that fills the
   masked lesion region with estimated healthy skin:
   `x_normal = G(x_disease ⊙ (1 − x_m), x_m)`.

## The no-healthy-baseline guarantee

The dataset's `healthy_reference` column (the clean source each synthetic lesion
was painted onto) is the ground-truth healthy baseline. **It is never read by
either trainer.**

- **MFSNet** trains on patch images + lesion masks only (healthy patches get an
  empty mask). No healthy skin target at all.
- **The inpainter** uses the **original self-supervised LaMa recipe**: a
  **random** hole is generated and the target is *that patch's own pixels*. The
  `healthy_reference` pairing is never read. By default it trains on **diseased
  patches (`label==1`)** — the analog of the paper's lesion-only HAM10000 — but
  `--patches healthy|all` is available. The real lesion masks are an
  **inference-time** input only (they say *where* to fill), exactly as paper
  Eq. 8; they are never training holes.

Why not use the lesion masks as training holes with a healthy target? That
would require the GT `healthy_reference` under the hole — the forbidden healthy
baseline — so it is intentionally NOT implemented. With a lesion-mask hole and
self-supervision the only target is the lesion itself, which would teach the
model to *regenerate* lesions, not remove them.

## Files

| file | purpose |
|------|---------|
| `mfsnet_model.py` | MFSNet architecture, copied **verbatim** from `../interpolate/mfsnet_train.py` (only change: a `pretrained=False` flag so it trains from scratch — no layer/param change). |
| `masks.py` | LaMa-style random mask generator (brush + box), optional real-lesion-shape bank. |
| `data.py` | `XXXX-34` datasets: `HandsSegDataset`, `HandsInpaintDataset`. |
| `ffc_inpainter.py` | FFC ResNet generator, PatchGAN discriminator, VGG perceptual loss. |
| `train_mfsnet.py` | segmentation trainer (original MFSNet hyperparameters preserved). |
| `train_inpainter.py` | self-supervised inpainter trainer. |

## Train

```bash
cd skin-disease-diffusion/hands

# 1) MFSNet segmentor (from scratch; original defaults: lr 1e-4, size 224)
python train_mfsnet.py --data_root /workspace/dataset/hands_fake_disease \
    --out runs/mfsnet --batchsize 32

# 2) FFC inpainter (paper-faithful: diseased patches, random masks)
python train_inpainter.py --data_root /workspace/dataset/hands_fake_disease \
    --out runs/inpainter --batch_size 16 --size 256

#   train set:            --patches diseased|healthy|all   (default diseased)
#   (optional) lesion-shaped random holes: --use_lesion_masks --lesion_prob 0.3
#   disable adversarial / perceptual:      --no_adv   --perceptual_weight 0
```

Each inpainter sample grid (in `runs/inpainter/samples/`) shows, per row block:
masked input · mask · inpainted composite · original healthy patch.

## Inference (healthy-skin generation)

Load `runs/inpainter/inpainter_best.pth` and run, per diseased patch with its
mask `m` (from MFSNet or the GT `mask` column):

```python
pred = gen(torch.cat([img * (1 - m), m], dim=1))
x_normal = img * (1 - m) + pred * m   # composite: keep skin, fill the lesion
```
