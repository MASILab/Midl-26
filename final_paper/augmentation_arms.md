# Augmentation arms in `tab:fst_stratified`: what each one adds

Sources: `aug_pipeline/plan.py` (sampling), `aug_pipeline/generate.py` (swaps),
`aug_pipeline/README.md`, `final_paper/quick_ci.py` (which arms are in the table), the local
copy of the dataset's `XXXX-34` (`try7/XXXX-34`, identical splits: 4240 / 790 / 1049),
and XXXX-5's random-list log (`other_study_code/.../disease_resnet_aug20_scci_256.log`).

**Exact** = reproduced here with `plan.py`'s own code (`patient_groups`, `allocate`).
**Expected** = depends on random donor draws that are only in the server's `plan.csv`; see the
command at the end for the exact numbers.

## Arms in the table

| Column | Arm (output dir) | Sampling | Swap |
|---|---|---|---|
| No Aug. | `none` | none | none |
| Duplication | `dup_balanced` | balanced cell counts | none: copies of real patches |
| Ours (P), balanced | `try9_soft_dice_rmmd_balanced_anylabel` | balanced_anylabel | pigmentation only |
| SCCI (P), balanced | `scci_unlab_balanced_anylabel` | balanced_anylabel | SCCI skin-colour swap |
| Ours (PTD), balanced | `try9_soft_dice_rmmd_balanced_anylabel_ptd` | balanced_anylabel | pig / tex / dis mix |
| SCCI (P), random | `scci_unlab_random` | random | SCCI skin-colour swap |
| Ours (P), random | `try9_soft_dice_rmmd_random` | random | pigmentation only |
| Ours (PTD), random | `try9_soft_dice_rmmd_random_ptd` | random | pig / tex / dis mix |

The SCCI columns are the **`scci_unlab_*`** arms (SCCI retrained on labeled + unlabeled
training patches, like our generator), not the older `scci_*` arms (`quick_ci.py` lines 53–54).
The caption does not say this; consider adding it.

Every arm adds **848 synthetic patches** (20% of 4240) to the **training split only**. SCCI and
our model use the **same plan** (same sources, cells and donor pools) for a given sampling;
only the generator and the random donor draws differ (SCCI draws its own donor uniformly from
the same pool file).

## Swap types (our model, `generate.py`)

| Mode | Output | Texture T | Pigmentation P | Disease μ | Label / mask |
|---|---|---|---|---|---|
| pig (P) | D(T_src, P_donor, μ_src) | source | donor | source | source's |
| tex | D(T_donor, P_src, μ_src) | donor | source | source | source's |
| dis | D(T_src, P_src, μ_donor) | healthy source | healthy source | an erythema patch | erythema / donor's mask |

A pig swap changes skin tone. tex and dis keep the source's tone, so their tone group is the
source's group.

## Splits and categories before augmentation (exact)

Tone group = patient-level median ITA of the patient's healthy patches; light = ITA > 28°
(FST I–III), dark = ITA ≤ 28° (IV–VI). Same rule as the caption.

| Split | Light healthy | Light diseased | Dark healthy | Dark diseased | Total | Patients (light / dark) | Patients with erythema (light / dark) |
|---|---:|---:|---:|---:|---:|---|---|
| train | 1402 | 458 | 2087 | 293 | 4240 | 16 / 23 | 8 / 10 |
| val | 213 | 106 | 450 | 21 | 790 | 3 / 5 | 1 / 1 |
| test | 512 | 259 | 195 | 83 | 1049 | 5 / 4 | 3 / 2 |

Training P(diseased | light) = 0.246, P(diseased | dark) = 0.123: dark skin is the majority
but half as likely to be diseased, so "dark → healthy" is a shortcut a classifier can learn.

**Val and test are never augmented.** The IV–VI test row is 278 patches from 4 patients, only
2 of whom have erythema (83 patches). That is why IV–VI AUROC has SD ≈ ±0.04.

## Sampling strategies

### Balanced (`balanced_anylabel`): used by Ours (P), SCCI (P) and Ours (PTD)

Target: make tone independent of label, P\*(g, y) = P(g) · P(y) (Kamiran & Calders 2012),
keeping both marginals. Patches can only be added, so each cell gets
max(0, M · P(g)P(y) − n(g, y)), with M chosen so the additions total 848. Nothing is tuned.

| Cell | Before | Added | After |
|---|---:|---:|---:|
| light healthy | 1402 | **+410** | 1812 |
| light diseased | 458 | **+0** (already above target) | 458 |
| dark healthy | 2087 | **+232** | 2319 |
| dark diseased | 293 | **+206** | 499 |
| **total** | 4240 | +848 | 5088 |

P(diseased | light) 0.246 → **0.202**; P(diseased | dark) 0.123 → **0.177**. The gap halves
but cannot close by adding 848 patches.

**Ours (P) and SCCI (P):** every added patch is a pigmentation swap of a source from the
**other** tone group, with the same label. The P donor is drawn uniformly from all patches of
the target group, either label ("anylabel").
- +410 light healthy = dark healthy sources recoloured light
- +232 dark healthy = light healthy sources recoloured dark
- +206 dark diseased = light erythema sources (with masks) recoloured dark, so these are light-skin lesions on dark skin

Sources are drawn without replacement.

**Ours (PTD):** same cells and counts. Each cell is split between modes: erythema cells into
thirds (pig / tex / dis), healthy cells into halves (pig / tex). P and T donors come from the
target group, any label. Every source is used at most once.

| Cell (+added) | pig | tex | dis |
|---|---:|---:|---:|
| dark diseased (+206) | 69: light erythema source → dark P | 69: dark erythema source, T from a dark patch (keeps its own P and lesion) | 68: dark healthy source + μ of an erythema patch of **any** tone group (mask = that patch's) |
| dark healthy (+232) | 116: light healthy → dark P | 116: dark healthy, T from a dark patch | 0 |
| light healthy (+410) | 205: dark healthy → light P | 205: light healthy, T from a light patch | 0 |
| **total (848)** | **390** | **390** | **68** |

The category counts are identical to Ours (P). The content of the dark-erythema cell is very
different: only **69 of 206** are light lesions placed on dark skin (vs 206 in Ours (P)). 69 are
existing dark lesions re-textured. 68 are transplanted lesions, from either tone group, and
their visibility after the transplant is not checked. A texture donor can be an erythema patch,
whose texture may carry lesion structure. The README's `_ptd_v2` arm was made to fix exactly
this. The table uses v1.

### Duplication (`dup_balanced`)

The same cell counts as balanced (+410 light healthy, +232 dark healthy, +206 dark diseased,
+0 light diseased). Each added patch is an **exact copy of a real patch from that same cell**,
drawn with replacement. There is no generator and no new appearance. It tests whether
**rebalancing alone** (upsampling, Idrissi et al. 2022) explains the effect. The +206 dark
erythema copies come from only 293 real patches from 10 patients, so many are repeats.

### Random (`random`): used by Ours (P) and SCCI (P)

Sources: the fixed 848-patch list `/XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv` that the earlier
20% arms used. Its composition, by **source** tone (exact)\*:

| Source cell | light healthy | light diseased | dark healthy | dark diseased | total |
|---|---:|---:|---:|---:|---:|
| sources | 310 | 91 | 388 | 59 | 848 |

\*From the 848-name list `scci_seed_donors.csv` (local copy). Its label mix, 698 healthy and 150
diseased, matches XXXX-5's random-arm log exactly (train 5088 = 4187 healthy + 901 diseased).
Run `cmp` on XXXX-9 to confirm it is the same file.

Each source gets the pigmentation of a donor drawn **uniformly from all training patches**,
ignoring tone and label. Labels are unchanged (**+698 healthy, +150 diseased, exact**). The
output's tone is the donor's tone, so the category counts depend on the draws. The expected
values below use P(light donor) = 1860 / 4240 = 0.44:

| Cell | Before | Added (expected) | After (expected) |
|---|---:|---:|---:|
| light healthy | 1402 | ≈ +306 | ≈ 1708 |
| light diseased | 458 | ≈ +66 | ≈ 524 |
| dark healthy | 2087 | ≈ +392 | ≈ 2479 |
| dark diseased | 293 | ≈ +84 | ≈ 377 |

P(diseased | light) 0.246 → ≈ **0.235**; P(diseased | dark) 0.123 → ≈ **0.132**. Random sampling
barely touches the tone–label correlation. About half of the swaps land in the source's own
tone group (≈ 421 of 848 change group), so many are near-copies in colour.

### Random PTD (`random_ptd`)

Same 848 sources, split per source cell. Erythema rows go into thirds (pig / tex / dis) and
healthy rows into halves (pig / tex). P and T donors come from **any** training patch.

| Source cell | pig | tex | dis |
|---|---:|---:|---:|
| light diseased (91) | 31 | 30 | 30 |
| dark diseased (59) | 20 | 20 | 19 |
| light healthy (310) | 155 | 155 | 0 |
| dark healthy (388) | 194 | 194 | 0 |
| **total (848)** | **400** | **399** | **49** |

A dis row replaces its erythema source with a random **healthy** patch of the same tone group
(one not otherwise in the plan), then adds μ from an erythema patch of any group. So label and
tone counts match `random`: +698 healthy, +150 diseased. tex and dis rows keep their source's
tone; only the 400 pig rows move tone at random. Expected additions: light healthy ≈ +308,
light diseased ≈ +82, dark healthy ≈ +390, dark diseased ≈ +68. Expected after:
P(diseased | light) ≈ 0.240, P(diseased | dark) ≈ 0.127.

## What the segmentation model sees

nnU-Net trains only on erythema patches with masks: 751 real plus the arm's synthetic diseased
patches. That is +206 for the balanced arms (+206 duplicates for Duplication) and +150 for the
random arms. Healthy additions affect only the ResNet. This is consistent with Dice barely
moving (.872–.889) in every arm.

## Reading the results

**AUROC.**
- **Balanced Ours (P) is the strongest arm:** best overall (.838), IV–VI tied for best (.605),
  and I–III kept (.906).
- **Duplication matches it on IV–VI (.603)** with no generator at all. So the dark-skin gain from
  balanced sampling is mostly the **rebalancing**, not new appearance. What the generator adds
  over duplication is not hurting the light group and the overall score: Duplication drops
  I–III to .879 and Dice to .873, while Ours (P) keeps .906 / .883.
- **SCCI (P) balanced hurts** overall (.763) and I–III (.834) with the identical plan, so the
  generator matters: same cells and sources, worse images.
- **Ours (PTD) balanced is worst on IV–VI (.455, below no-aug .482).** It has the same counts
  as Ours (P), but only 69 of its 206 dark-erythema patches are light lesions moved onto dark
  skin. The rest are re-textured dark lesions and transplants whose visibility is unchecked.
  This is the v1 design problem `_ptd_v2` was made to fix.
- **In random sampling, PTD is the best of ours** (.831 overall, .564 IV–VI, tied with SCCI's
  .558). Random barely changes the tone–label balance, so any gain there must come from
  appearance diversity, and the T/μ swaps add more of it than P-only (.499).

**Dice.** Every arm is within about 0.017 of no augmentation (.889, the highest). None of the
augmentations help segmentation, and Duplication (.873) and random PTD (.872) are lowest.

**Caveats.**
- Each arm is one training seed.
- The IV–VI test group has 2 patients with erythema, and SD ≈ 0.04 there. A 0.05 IV–VI
  difference is only about 1 to 1.5 SD, and the bootstrap is over patches, not patients, so it
  is optimistic.
- `stats.py`'s patient-cluster bootstrap and leave-one-patient-out output say which
  differences survive.

## Table nits

- `\multirow{AUROC}` is missing its arguments: use `\multirow{3}{*}{AUROC}`.
- The column order differs between the groups: balanced is Ours (P), SCCI (P), Ours (PTD), and
  random is SCCI (P), Ours (P), Ours (PTD). Use the same order in both.
- Say that SCCI was retrained with the unlabeled patches, if that is the intended comparison.

## Exact counts for the random arms (run on XXXX-9)

```bash
# OUT = the OUT_DIR you passed to run.sh (the folder holding plans/)
cd /path/to/XXXX-18 && python - "$OUT" <<'EOF'
import csv, sys
from collections import Counter
sys.path.insert(0, 'aug_pipeline')
from plan import patient_groups
OUT = sys.argv[1]
meta = list(csv.DictReader(open('/XXXX-31/XXXX-11/XXXX-1/oct_NIH/256_patches_more_disease/XXXX-34')))
train = [r for r in meta if r['split'] == 'train']
grp = patient_groups(train)
pid = {r['image']: r['patient_id'] for r in train}
for strat in ('random', 'random_ptd', 'balanced_anylabel', 'balanced_anylabel_ptd', 'dup_balanced'):
    c = Counter()
    for r in csv.DictReader(open(f'{OUT}/plans/{strat}/plan.csv')):
        moves_tone = r['mode'] in ('', 'pig') and r['donor_image']   # pig swap: donor's tone
        tone = grp[pid[r['donor_image'] if moves_tone else r['source_image']]]
        c[(tone, r['label'], r['mode'] or 'pig/dup')] += 1
    print(strat, sorted(c.items()))
EOF
cmp /XXXX-31/XXXX-11/XXXX-5/scci/gvhd_aug20_rel.csv /XXXX-31/XXXX-11/XXXX-5/comparison_midl/scci_seed_donors.csv && echo same list
```

For a dup row, `donor_image` is empty, so its tone is the source's (its own cell). This
assigns tone by the target patient group, as the plan does; `aug_list.csv` additionally records
each generated image's own ITA.
