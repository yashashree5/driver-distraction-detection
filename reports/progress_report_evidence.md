# Progress report: evidence pack (internal, do not submit)

Facts pulled from the repo on 2026-11-28, each with its source. This is raw material for the
team to write the report from. It is not report text. Numbers are copied from files; nothing
here is estimated unless it says so.

---

## 0. Fix before writing (these affect the grade directly)

| # | Issue | Evidence | What to do |
|---|---|---|---|
| A | **The test set has already been evaluated for all 5 runs.** | `train.py` `main()` calls `evaluate(model, loaders["test"])` after every run; `01_baseline_cnn.ipynb` cell 6 does the same. `03_transfer_confusion.ipynb` picks the checkpoint whose *test* accuracy matches the JSON. | The rubric requires you to say so. Model selection did use val (best epoch = max val acc, `train.py` `fit()`), so state that clearly. From now on: report **val** in the main table, freeze the existing test numbers, and stop printing test after each run (e.g. a `--no-test` flag). Change notebook 03 to match the checkpoint on **val** accuracy. |
| B | **MobileNetV2 fine-tuned has two different test results.** | The training log in `02_transfer_learning.ipynb` cell 17 and `results/mobilenet_v2_fine_tuned_driverwise.json` both say acc **0.7998**, F1 0.8076, loss 0.7787. The summary table in the same notebook (cell 19, read from Drive) says acc **0.7702**, F1 0.7795, loss 0.9305. | Something on Drive overwrote the JSON (a re-run?). Find out which run is which before reporting either number. If it was a second run, then you have 2 runs, which is useful variance evidence. |
| C | **The results table needs validation metrics, but val macro-F1 was never logged.** | The JSONs hold per-epoch `val_acc` and `val_loss` only. | Load each best checkpoint and run `evaluate()` + `summarize()` on `loaders["val"]`. That takes about 1–2 min per model on a T4. The duplicate checkpoint files on Drive (`...(4).pt`) mean you must confirm which file is the best epoch; match on val acc at the best epoch (values in §3). |
| D | **Every run uses one seed (42).** | `train.py` `set_seed()`; README "Seed: 42 for every run". | You cannot claim "X beats Y" yet. Say so, and put the seed plan in §5. |
| E | **No pipeline sanity checks are recorded yet.** | There is no tiny-batch overfit, no initial-loss check, and no sample prediction grid. The baseline notebook outputs were cleared. | Cheap ones to run: (1) loss at step 0 should be about ln 10 = **2.303**; (2) overfit about 32 images to ~100% train acc; (3) print one batch's shape (32,3,224,224), min/max after normalisation (about −2.1…2.6) and label range 0–9; (4) cross-check `eval.summarize` accuracy against `sklearn.metrics.accuracy_score`. Unit tests exist (53 test functions in `tests/`); run `pytest` and report the pass count. |
| F | **Experiment 4 (Grad-CAM) has not started.** Experiment 3 is done (updated 2026-11-29, see §3b). | `gradcam.py` is listed in the README but does not exist. | Report it honestly as "not started", with the plan. |

---

## 1. Updated scope and methods: facts

**Task.** 10-class image classification of driver behaviour, State Farm Distracted Driver
Detection (Kaggle). Labeled train set only (22,424 images).

**Question in the README.** How much does a random image split inflate accuracy compared with
a split that holds out whole drivers? *The team must write the formal research question and
hypotheses, and list every change since the approved proposal. The proposal is not in the
repo, so I could not check this.*

**Models implemented** (`models.py`):

| Model | Architecture | Pretrained weights | Trainable params | Total params |
|---|---|---|---|---|
| Baseline CNN (reference) | 4 conv blocks [2×(3×3 conv, BN, ReLU), maxpool], channels 32/64/128/256 → GAP → dropout 0.5 → linear | none (from scratch) | 1,175,786 ¹ | 1,175,786 |
| ResNet-18 frozen | torchvision ResNet-18, new 10-way `fc` | `ResNet18_Weights.DEFAULT` (ImageNet-1k) | 5,130 | 11,181,642 |
| ResNet-18 fine-tuned | same, all layers trainable | same | 11,181,642 | 11,181,642 |
| MobileNetV2 frozen | torchvision MobileNetV2, new 10-way last linear | `MobileNet_V2_Weights.DEFAULT` (ImageNet-1k) | 12,810 | 2,236,682 |
| MobileNetV2 fine-tuned | same, all layers trainable | same | 2,236,682 | 2,236,682 |

¹ Computed by hand from the layer definitions, because torch is not installed locally. Please
confirm with `count_parameters(build_model("baseline"))`. The transfer-model counts are
copied from the Colab training logs.

**Input.** Every image is resized to 224×224 (squashing the 4:3 frame) and normalised with
ImageNet mean/std.

**Training setup** (`train.py`, `data.py`; identical for all 5 runs unless noted):
- Optimizer: AdamW, lr 1e-3, weight decay 1e-4, cosine annealing with T_max = 15.
- Fine-tuned runs: backbone lr = 0.1 × head lr = **1e-4**. `backbone_lr: null` in the JSON
  means the default multiplier of 0.1 applied (`TransferLearningModel.backbone_lr_multiplier`).
- Loss: cross-entropy. Batch 32. Up to 15 epochs. Early stopping with patience 5 on val acc,
  restoring the best-val-acc checkpoint.
- Augmentation (train only): RandomResizedCrop(scale 0.8–1.0, ratio 0.9–1.1), RandomRotation(±10°),
  ColorJitter(0.2/0.2/0.2). **No horizontal flip**, because it swaps the left/right classes
  (c1↔c3, c2↔c4).
- Seed 42 (random, numpy, torch, cuda); seeded DataLoader generator and worker init.

**Reused vs written:**
- Reused: PyTorch/torchvision (models, ImageNet weights, transforms), scikit-learn
  (`f1_score`, `classification_report`, `confusion_matrix`), pandas/numpy/matplotlib, the
  Kaggle dataset.
- Team-written (git authorship): EDA notebook, `make_splits.py` (search over 2,000 driver
  draws), `data.py`, tests (Srinidhi Gowda); `BaselineCNN`, `train.py`, `eval.py`, baseline run
  (sriram2930); transfer-learning wrappers with parameter groups, frozen/fine-tune switch, inference
  benchmark helper, Colab notebooks 02/03 (Yashashree Shinde). *Check this against who actually
  did what. Member 4 does not appear in the git history.*

**Status:** Exp 1 done (1 seed) · Exp 2 done (1 seed; MobileNet issue B open) · Exp 3 done for baseline
and both fine-tuned models (1 seed; PR #8) · Exp 4 not started.

**Pipeline diagram.** Not drawn yet. Stages: `driver_imgs_list.csv` → `make_splits.py` →
`splits/*.csv` → `data.py` (resize, normalise, augment) → `models.py` → `train.py` (AdamW,
early stop on val) → best checkpoint → `eval.py` (acc, macro-F1, log loss, per-driver,
confusion).

---

## 2. Data and evaluation protocol: facts

**Data checks** (`00_eda.ipynb` outputs): 22,424 rows = 22,424 files on disk; 0 duplicate
filenames; 0 missing values; all images 640×480 RGB; 10 classes from 1,911 (c8) to 2,489 (c0),
a 1.30× spread, so majority-guess accuracy is 11.1%; 26 drivers with 346–1,237 images each
(3.6×); all 260 driver×class cells non-empty, but p072 has only 2 images of c7 and 6 of c5.
*Not checked yet:* near-duplicate frames *within* a driver (they are video frames, see
`figures/eda_same_driver_frames.png`), mislabeled images, and corrupted JPEGs (EDA only reads
headers).

**Driver-wise split** (`splits/driverwise.csv`; recomputed from the CSV, no driver overlap
between any pair of splits):

| Split | Images | Drivers | Images per class c0…c9 |
|---|---|---|---|
| train | 15,568 (69.4%) | 18 (incl. p072, forced) | 1733 1592 1645 1621 1618 1588 1622 1366 1326 1457 |
| val | 3,414 (15.2%) | p021 (1237), p035 (848), p041 (605), p045 (724) | 364 351 351 352 356 356 352 313 280 339 |
| test | 3,442 (15.3%) | p024 (1226), p042 (591), p047 (835), p050 (790) | 392 324 321 373 352 368 351 323 305 333 |

The drivers were picked by a search over 2,000 random draws (seed 42), minimising the gap to the
target image share plus the gap to the overall class mix. Model accuracy was never used.
`random.csv` has the same split sizes, stratified by class, with all 26 drivers in every split.

**Metrics** (`eval.py`): primary metric is accuracy on the driver-wise split. Secondary metrics
are macro-F1 (sklearn, `average="macro"`) and mean cross-entropy (log loss), plus per-driver
accuracy and per-class P/R/F1.

**Model selection:** best epoch chosen by **val** accuracy; early stopping on val. No
hyperparameter search has been run, so all hyperparameters are fixed defaults. **Test has been
evaluated (see issue A).**

---

## 3. Results: facts (driver-wise split, seed 42, 1 run each)

| Model | Epochs run | Best epoch | **Val acc** @best | Val loss @best | Train acc @best | Val macro-F1 | Test acc | Test macro-F1 | Test loss | Val − test |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 15 | 10 | **0.877** | 0.349 | 0.989 | *TODO (C)* | 0.777 | 0.781 | 0.685 | +10.0 pt |
| ResNet-18 frozen | 14 (ES) | 9 | **0.551** | 1.499 | 0.831 | *TODO* | 0.446 | 0.433 | 1.704 | +10.4 pt |
| ResNet-18 fine-tuned | 15 | 14 | **0.941** | 0.245 | 1.000 | *TODO* | 0.884 | 0.883 | 0.553 | +5.7 pt |
| MobileNetV2 frozen | 15 | 13 | **0.590** | 1.196 | 0.851 | *TODO* | 0.422 | 0.393 | 1.732 | +16.8 pt |
| MobileNetV2 fine-tuned | 14 (ES) | 9 | **0.903** | 0.376 | 0.999 | *TODO* | 0.800 *(or 0.770, see B)* | 0.808 | 0.779 | +10.3 pt |

Sources: `results/*.json`, `02_transfer_learning.ipynb`.

**Compute** (Colab Tesla T4, 15 GB; `time` output in notebook 02):

| Run | s/epoch | Wall clock |
|---|---|---|
| ResNet-18 frozen | 163–179 | 40 m 32 s |
| ResNet-18 fine-tuned | 172–184 | 44 m 57 s |
| MobileNetV2 frozen | 169–179 | 43 m 58 s |
| MobileNetV2 fine-tuned | 180–189 | 43 m 28 s |
| Baseline | *unknown: notebook outputs were cleared; ask sriram2930* | |

Notable: frozen and fine-tuned runs take nearly the **same** time per epoch, even though the
frozen runs train 5k–13k parameters instead of 2–11M. The likely cause is the input pipeline
(JPEG decode of 640×480 images with `num_workers=2`). This is worth testing (GPU utilisation,
more workers, pre-resized cache) and it belongs in the compute trade-off section. Inference
latency: `models.benchmark_inference()` exists but has not been run.

**Baseline per-driver test accuracy** (`baseline_driverwise.json`): p024 0.862 · p042 0.929 ·
p047 0.831 · **p050 0.475**.

**Curves:** `figures/baseline_curves.png` exists. Baseline val loss spikes at epochs 5 and 8
(1.48, 1.55) while train loss falls smoothly; train acc reaches 0.998 against a val peak of 0.877.
No curve figures exist for the transfer runs yet, but the histories are in the JSONs.
Fine-tuned ResNet: train acc 1.000 from epoch 10; val acc rises steadily to 0.941 with no
collapse. Frozen runs: train acc keeps rising (0.83–0.85) while val stays flat at 0.50–0.59.

**Comparisons that are NOT matched** (label these in the report): baseline vs transfer differ
in pretraining; fine-tuned vs frozen differ in trainable parameters and learning-rate schedule
per group. All runs are single-seed.


## 3b. Experiment 3: random split vs driver-wise split (added 2026-11-29)

Same settings and seed as the driver-wise runs; only the split file changes. Sources:
`results/*_random.json` (copied from Drive), executed `notebooks/04_random_vs_driverwise.ipynb`,
`figures/split_comparison.png`. Random split: all 26 drivers in train, val and test.

| Model | Best epoch | Val acc @best | Train acc @best | Test acc | Test macro-F1 | Test loss | Wall clock | Driver-wise test acc | Inflation |
|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 12 / 15 | 0.994 | 0.994 | 0.996 | 0.996 | 0.020 | 51 m 33 s | 0.777 | +21.9 pt |
| ResNet-18 fine-tuned | 3 / 8 (ES) | 0.993 | 0.993 | 0.994 | 0.994 | 0.022 | 25 m 48 s | 0.884 | +11.0 pt |
| MobileNetV2 fine-tuned | 12 / 15 | 0.993 | 1.000 | 0.997 | 0.997 | 0.018 | 47 m 55 s | 0.800 | +19.7 pt |

- Frozen-backbone runs were not repeated on the random split (`RUN_FROZEN = False`).
- Drive copies of the driver-wise JSONs are byte-identical to `results/`, so the MobileNetV2
  0.800 vs 0.770 question (issue B) is not explained by a different file on Drive.
- Baseline random run: 202–210 s/epoch, vs 163–189 s for the driver-wise transfer runs.

---

## 4. Error analysis: material available

- `figures/baseline_confusion.png` is on the **test** set. Row-normalised recall: c7 0.98, c1 0.91,
  c2 0.89, c3 0.86, c4 0.82, c8 0.76, c5 0.75, c6 0.71, c0 0.70, **c9 0.40**.
  Largest confusions: c9→c7 0.37, c9→c8 0.23, c0→c9 0.22, c6→c0 0.17, c5→c0 0.12, c5→c9 0.11,
  c2→c8 0.11, c8→c6 0.12, c8→c7 0.10.
- The ResNet-18 fine-tuned confusion matrix and per-image predictions CSV come from notebook 03,
  but the committed copy has no outputs. The files should be in Drive `DL Final Project/confusion/`.
- **Six annotated examples are still needed** (successes and failures). The predictions CSV
  from notebook 03 gives you paths plus true/pred labels for this. Pick them from **val** if you
  can, to keep test untouched from here on.

Candidate failure modes the data points to. *The team writes the explanation and the test
for each; these are only pointers:*
1. **Driver p050** gets 47% vs 83–93% for the other test drivers (baseline). Look at its
   images and at per-driver accuracy for the other models and the val drivers.
2. **c9 "talking to passenger"** is absorbed into c7/c8, and c0 leaks into c9. These classes
   share a head turned to the right with no object in hand.
3. **There is a consistent val > test gap of 6–17 points for every model.** With 4 drivers per
   split, driver identity may dominate the variance. A possible test is grouped (leave-drivers-out)
   cross-validation.
4. **Frozen backbones generalise poorly** (train 0.83–0.85, val 0.55–0.59). Note: in `fit()`,
   `model.train()` still updates BatchNorm running statistics in "frozen" backbones, because
   `requires_grad=False` does not stop that. So "frozen" is not strictly a linear probe. This
   is a confound worth one controlled ablation (BN in eval mode vs train mode).

---

## 5. Planning inputs

- Per-run cost: about 45 min on a T4 at 15 epochs. A rough budget for what remains (estimate,
  check against your plan): Exp 3 at 2–3 models × 1 run ≈ 2 h; 3 seeds for the main comparison
  (2 more seeds × 2–3 models) ≈ 3–4.5 h; Grad-CAM is inference only, ≈ minutes per model.
  Colab session limits and GPU availability are a real risk.
- Ablations that would fit with the existing code: frozen vs fine-tuned (already run); BN
  eval vs train in frozen mode; backbone-lr multiplier; augmentation on/off; ResNet vs MobileNet
  accuracy against params/latency (`benchmark_inference`).

## 6. Team: from git history

| Person (git) | Commits |
|---|---|
| Srinidhi Gowda | scaffold, EDA notebook + figures, `make_splits.py`, split files, `data.py`, tests (Nov 15–22) |
| Sreeram Achutuni (sriram2930) | `BaselineCNN`, `train.py`, `eval.py`, baseline results (Nov 24–26) |
| Yashashree Shinde | transfer models, Colab support, notebook 02 + results, PR merges (Nov 27); notebook 03 untracked |
| Saketh Marru (Grad-CAM) | no commits yet; Experiment 4 in progress. |

Reviewers: PRs #2–#6 were all merged by Yashashree Shinde. Record who reviewed each one.
