# Driver Distraction Detection

Deep Learning final project. We classify dashboard-camera images of drivers into 10 behaviour
classes using the [State Farm Distracted Driver Detection](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection)
dataset, and measure how much a random train/test split inflates accuracy compared with a
split that holds out whole drivers.

## The four experiments

| # | Experiment | Owner |
|---|---|---|
| 1 | Baseline CNN trained from scratch | Member 2 |
| 2 | ResNet-18 and MobileNetV2 with transfer learning, frozen vs fine-tuned | Member 3 |
| 3 | Random split vs driver-wise split (leakage) | Member 1 |
| 4 | Grad-CAM heatmaps | Member 4 |
| – | Web demo (`app/`) | Member 4 |

## Classes

| Label | Behaviour | Label | Behaviour |
|---|---|---|---|
| c0 | safe driving | c5 | operating radio |
| c1 | texting (right) | c6 | drinking |
| c2 | phone call (right) | c7 | reaching behind |
| c3 | texting (left) | c8 | hair and makeup |
| c4 | phone call (left) | c9 | talking to passenger |

## Repo layout

```
.
├── README.md
├── requirements.txt
├── data.py            Member 1        dataset, transforms, data loaders
├── make_splits.py     Member 1        builds the two split files
├── train.py           Member 2        shared training loop and CLI
├── eval.py            Member 2        metrics, per-class report, per-driver accuracy, confusion matrix
├── models.py          Members 2, 3    baseline CNN, ResNet-18, MobileNetV2, size/latency helpers
├── gradcam.py         Member 4        Grad-CAM, checkpoint loading, report figures (Experiment 4)
├── app/               web demo: upload an image, get the class and its Grad-CAM
├── splits/            driverwise.csv, random.csv (the only splits anyone uses)
├── notebooks/
│   ├── 00_eda.ipynb                  dataset exploration, writes figures/eda_*.png
│   ├── 01_baseline_cnn.ipynb         Experiment 1
│   ├── 02_transfer_learning.ipynb    Experiment 2 (Colab)
│   ├── 03_transfer_confusion.ipynb   confusion matrix + predictions for fine-tuned ResNet-18 (Colab)
│   ├── 04_random_vs_driverwise.ipynb Experiment 3 (Colab)
│   ├── 05_progress_checks.ipynb      sanity checks + validation metrics, no training (Colab)
│   └── 06_gradcam.ipynb              Experiment 4: Grad-CAM figures + driver-focus numbers (Colab)
├── results/           one JSON per run: args, per-epoch history, test metrics
├── figures/           every plot that goes in the slides
├── tests/             unit tests (pytest)
├── reports/
│   ├── progress_report/              progress report (IEEE LaTeX + PDF)
│   ├── final_report/                 final IEEE report (LaTeX + PDF), draft
│   └── final_presentation/           final slides (.pptx), draft
├── data/              NOT in git: the dataset (see below)
└── checkpoints/       NOT in git: saved models live in the shared Drive
```

## Status

| # | Experiment | Status |
|---|---|---|
| 1 | Baseline CNN | Done on the driver-wise split (1 seed) |
| 2 | Transfer learning | All 4 runs done on the driver-wise split (1 seed); confusion matrix for the best model in notebook 03 |
| 3 | Random vs driver-wise split | Baseline and both fine-tuned models done on the random split (1 seed); notebook 04 |
| 4 | Grad-CAM | Done for both fine-tuned ResNet-18 models (driver-wise and random split); notebook 06 run on Colab. Baseline skipped: no checkpoint in Drive |
| – | Web demo | Done (`app/`); not yet tried with the trained checkpoints |
| – | Final report and slides | Drafts in `reports/`, Grad-CAM results included; UI screenshots still to add |

### Final report and slides

- `reports/final_report/final_report.tex` (IEEE conference format) covers Experiments 1–4 and the
  web demo. Build the PDF from that folder with `tectonic final_report.tex` or `pdflatex`. Figures
  are read from `figures/`.
- `reports/final_report/Group7_Final_Report.tex` (and `.pdf`) is the revised progress-report text,
  retitled "Final Report". It does not yet cover Experiment 4 or the web demo.
- `reports/final_presentation/final_presentation.pptx` has 16 slides with speaker notes.

Still to do:

1. Add two UI screenshots: the main view after uploading an image, and the view after clicking a
   class other than the top one. They go in report Figs. 6–7 and on slides 13–14, replacing the
   dashed boxes.
2. In `final_report.tex`, fill the three remaining red `[...]` gaps (search for `\fillin`): the
   demo's time per image (shown on the page under the image), the class named in the Fig. 7
   caption, and whether the MobileNetV2 0.800 vs 0.770 mismatch is resolved.

## Results so far

Driver-wise split, seed 42, one run per model. The best epoch is chosen on validation accuracy
(early stopping, patience 5, up to 15 epochs). Numbers are copied from `results/*.json`.

| Model | Best epoch | Val acc | Test acc | Test macro-F1 | Test log loss |
|---|---|---|---|---|---|
| Baseline CNN (from scratch) | 10 / 15 | 0.877 | 0.777 | 0.781 | 0.685 |
| ResNet-18, frozen backbone | 9 / 14 | 0.551 | 0.446 | 0.433 | 1.704 |
| **ResNet-18, fine-tuned** | 14 / 15 | **0.941** | **0.884** | **0.883** | **0.553** |
| MobileNetV2, frozen backbone | 13 / 15 | 0.590 | 0.422 | 0.393 | 1.732 |
| MobileNetV2, fine-tuned | 9 / 14 | 0.903 | 0.800 ¹ | 0.808 | 0.779 |

¹ The summary table in `02_transfer_learning.ipynb` (read from Drive) shows 0.770 for this run,
which differs from the JSON. This is still being checked.

What the numbers show so far:

- Fine-tuning matters a lot. Frozen ImageNet backbones reach only 42–45% test accuracy, below
  the from-scratch baseline. Fine-tuned ResNet-18 is the best model.
- Every model scores 6–17 points lower on the test drivers than on the validation drivers.
  With only 4 drivers in each split, which drivers are held out has a large effect.
- The baseline does poorly on test driver `p050` (47.5%, against 83–93% for the other three),
  and its weakest class is c9 "talking to passenger" (40% recall, mostly confused with c7 and c8).
  See `figures/baseline_confusion.png`.
- All results come from a single seed, so small differences between models are not yet reliable.

### Experiment 3: random split vs driver-wise split

The same models, settings and seed, trained on `splits/random.csv`, where all 26 drivers appear
in train, val and test. Random-split numbers are copied from `results/*_random.json`.
Inflation is random-split test accuracy minus driver-wise test accuracy.

| Model | Driver-wise test acc | Random test acc | Random test macro-F1 | Inflation |
|---|---|---|---|---|
| Baseline CNN | 0.777 | 0.996 | 0.996 | +21.9 pts |
| ResNet-18, fine-tuned | 0.884 | 0.994 | 0.994 | +11.0 pts |
| MobileNetV2, fine-tuned | 0.800 ¹ | 0.997 | 0.997 | +19.7 pts |

![Random vs driver-wise](figures/split_comparison.png)

- On a random split every model scores above 99%, and the three models look the same. With
  held-out drivers, they are 11–22 points lower and clearly differ.
- The from-scratch baseline gains the most from leakage (+21.9), consistent with it memorising
  driver and scene appearance rather than the pose. Fine-tuned ResNet-18 gains the least.
- The frozen-backbone runs were not repeated on the random split.
- Random-split runs are in `results/*_random.json`. Best epochs: baseline 12/15, ResNet-18
  3/8 (early stop), MobileNetV2 12/15. Checkpoints stay in the team Drive folder.

### Progress checks (notebook 05)

`notebooks/05_progress_checks.ipynb` re-checks the pipeline and the saved checkpoints without
training anything and without touching the test split. Full numbers are written to
`results/progress_checks.json` in the team Drive folder.

**Data checks**

- Both split files have all 22,424 images once: 15,568 train, 3,414 val, 3,442 test.
- Driver-wise split: 18 / 4 / 4 drivers in train / val / test, with no driver in two splits.
  Random split: all 26 drivers in every split.
- Every image was decoded: 0 unreadable or not 640×480 RGB, 0 byte-identical duplicates.
- A training batch is `(32, 3, 224, 224)` float32 with int64 labels in 0–9, and its values stay
  inside the range ImageNet normalisation allows (−2.118 to 2.640). See `figures/sample_batch.png`.

**Model sanity checks**

- Initial loss of untrained models on 512 validation images (expected ln 10 = 2.303):
  baseline 2.303, ResNet-18 2.559, MobileNetV2 2.325.
- The baseline CNN memorises 32 fixed training images: 100% accuracy by step 75, loss 0.0014
  at step 300.

**Validation metrics, recomputed from the checkpoints**

Accuracy was cross-checked with scikit-learn and macro-F1 by hand from the confusion matrix;
both match `eval.py`. Drive holds several copies of most checkpoints; for every run the copy
without a `(n)` suffix is the one whose validation accuracy matches the result JSON.

| Run | Split | Best epoch | Val acc | Val macro-F1 | Val log loss | Trainable params |
|---|---|---|---|---|---|---|
| Baseline CNN | driver-wise | – ² | 0.877 ² | – | – | 1,175,786 |
| ResNet-18, frozen | driver-wise | 9 | 0.551 | 0.532 | 1.499 | 5,130 |
| **ResNet-18, fine-tuned** | driver-wise | 14 | **0.941** | **0.940** | **0.245** | 11,181,642 |
| MobileNetV2, frozen | driver-wise | 13 | 0.590 | 0.592 | 1.196 | 12,810 |
| MobileNetV2, fine-tuned | driver-wise | 9 | 0.903 | 0.904 | 0.376 | 2,236,682 |
| Baseline CNN | random | 12 | 0.994 | 0.993 | 0.023 | 1,175,786 |
| ResNet-18, fine-tuned | random | 3 | 0.993 | 0.993 | 0.023 | 11,181,642 |
| MobileNetV2, fine-tuned | random | 12 | 0.993 | 0.993 | 0.031 | 2,236,682 |

² No `baseline_driverwise*.pt` checkpoint was found in Drive, so this run was not re-evaluated;
the value is from `results/baseline_driverwise.json`.

The 11 copies of the fine-tuned MobileNetV2 checkpoint score between 0.838 and 0.919 on
validation, which likely explains the 0.770 vs 0.800 test accuracy mismatch in footnote ¹.

CPU inference at batch size 1 (Colab, 2 threads): baseline 158.9 ms, ResNet-18 82.3 ms,
MobileNetV2 34.9 ms per image. This run had no GPU, so there are no T4 timings yet.

**Error analysis (fine-tuned ResNet-18, validation drivers)**

![Validation confusion matrix](figures/resnet18_fine_tuned_driverwise_val_confusion.png)

- Weakest classes: c9 "talking to passenger" (F1 0.806), c8 "hair and makeup" (0.898),
  c0 "safe driving" (0.901) and c5 "operating radio" (0.902).
- Most common mistakes: c5 radio → c9 passenger (43 images), c0 safe → c8 hair/makeup (28),
  c9 → c0 (21), c9 → c7 reaching behind (19).
- The most confident mistakes are made with confidence 1.00, for example safe driving
  predicted as texting (right) when the driver holds a phone low in the lap.

![Annotated validation examples](figures/annotated_examples.png)

## Getting the data

The dataset is not in this repo. It is one zip in the team's shared Google Drive folder:
`DL Final Project/data/statefarm_train.zip` (911 MB: all 22,424 labeled training images plus
`driver_imgs_list.csv`).

Unzip it into `data/` so the folder looks like this:

```
data/
├── driver_imgs_list.csv        subject, classname, img
└── imgs/train/c0 ... c9/       22,424 images, 640x480
```

**On your own machine**

```bash
unzip -q statefarm_train.zip -d data
```

**On Colab** (first add a shortcut to the shared `DL Final Project` folder in your My Drive)

```python
from google.colab import drive
drive.mount("/content/drive")

!git clone https://github.com/yashashree5/driver-distraction-detection.git
%cd driver-distraction-detection
!pip install -r requirements.txt
!unzip -q "/content/drive/MyDrive/DL Final Project/data/statefarm_train.zip" -d data
```

Unzipping onto the Colab disk is much faster than reading 22,424 small files from Drive.
In Colab, select **Runtime → Change runtime type → T4 GPU** (if available) before training.

## Experiment 4: Grad-CAM

`gradcam.py` computes Grad-CAM on the last convolutional stage of each model (baseline: last conv
block, 14×14; ResNet-18: `layer4`, 7×7; MobileNetV2: last `features` block, 7×7). It uses the same
test-time transform as `data.py`, and it only reads gradients of the activations, so the model's
weights are never changed.

```python
from gradcam import GradCAM, load_checkpoint, preprocess, overlay
model, arch = load_checkpoint("checkpoints/resnet18_fine_tuned_driverwise.pt")
cam = GradCAM(model, arch)
result = cam(preprocess(image))          # explains the predicted class; cam(x, 3) explains c3
overlay(image, result.heatmap).save("cam.png")
```

To make the report figures from the test drivers (one right and one wrong example per class, plus a
side-by-side comparison when several checkpoints are given):

```bash
python gradcam.py --checkpoint checkpoints/baseline_driverwise.pt \
                  --checkpoint checkpoints/resnet18_fine_tuned_driverwise.pt \
                  --checkpoint checkpoints/resnet18_fine_tuned_random.pt
```

`notebooks/06_gradcam.ipynb` does the same on Colab from the Drive checkpoints. It also measures how
much of each heatmap falls on the driver region, to test whether the random-split model looks at the
scenery more than the driver-wise one (the Experiment 3 story).

### Results (notebook 06, test drivers of the driver-wise split)

![Grad-CAM comparison](figures/gradcam_comparison.png)

Each group of three: the image, fine-tuned ResNet-18 trained on the driver-wise split, and the same
model trained on the random split.

- The driver-wise model looks at the evidence for each class: the phone and hands for texting, the
  hand at the head for a phone call, the cup for drinking, the dashboard for the radio. Its least
  confident answers are c4 phone call (left) (50%) and c8 hair and makeup (55%), where the heatmap
  sits on the arm and wheel.
- The random-split model looks at the same places, but with 99–100% confidence, because it trained
  on these drivers.

Driver share (fraction of the heatmap inside a box around the driver, 300 test images per model;
an even spread scores 0.503):

| ResNet-18 fine-tuned | Accuracy | All | Correct | Wrong |
|---|---|---|---|---|
| Driver-wise split | 0.863 | 0.694 | 0.694 | 0.688 |
| Random split | 1.000 | 0.687 | 0.687 | – |

The two models are nearly equal, so leakage shows up as overconfidence on familiar drivers, not as
attention to the background. Caveats:

- The baseline was skipped because `baseline_driverwise.pt` is not in Drive.
- The Drive copy of `resnet18_fine_tuned_driverwise.pt` scores 0.877 on test, not the recorded 0.884.
  It is a different saved copy from the same run.
- The driver box cuts off the hands on the wheel and the radio, so texting (0.53–0.57) and radio
  (0.56) get the lowest driver share.

## Web demo

A local web page to try the models: drop in a dashboard-camera image, and it shows the predicted
behaviour with its confidence, all 10 class probabilities and the Grad-CAM heatmap. Click any class to
see what in the image supports it. You can switch between models and between the original, overlay
and heatmap views.

```bash
pip install -r requirements.txt
# put checkpoints from the team Drive into ./checkpoints (any <tag>.pt written by train.py), then:
python app/server.py
# or point it at the Drive folder directly:
python app/server.py --checkpoint-dir "/path/to/DL Final Project/checkpoints"
```

Open http://127.0.0.1:8000. The model menu lists every checkpoint found, with its recorded test
accuracy from `results/<tag>.json`; driver-wise models come first. Drive copies with a `(1)` suffix
are ignored. It picks CUDA or Apple MPS if present, otherwise CPU; after the first request loads the model, each image takes well under a second.
The test drivers' images from `data/imgs/train/` are good inputs, since no model trained on them.

## Setup

```bash
pip install -r requirements.txt
```

## Loading the data in your code

`data.py` gives you the train, val and test loaders for a split file. It already does the
resize to 224×224, the ImageNet normalisation and the augmentation, so do not add your own.

```python
from data import make_loaders

loaders = make_loaders("splits/driverwise.csv", data_dir="data")
for images, labels in loaders["train"]:
    ...  # images: (32, 3, 224, 224), labels: (32,)
```

For Experiment 3, pass `"splits/random.csv"` instead. The split files are explained in
[splits/README.md](splits/README.md).

### Training runs

`train.py` trains one model, picks the best epoch on validation accuracy, then writes
`checkpoints/<tag>.pt` and `results/<tag>.json` (for example `resnet18_fine_tuned_driverwise`)
under `--output-dir`.

```bash
# Experiment 1
python train.py --model baseline --split splits/driverwise.csv

# Experiment 2
python train.py --model resnet18 --split splits/driverwise.csv --output-dir "/content/drive/MyDrive/DL Final Project"
python train.py --model resnet18 --split splits/driverwise.csv --no-frozen --output-dir "/content/drive/MyDrive/DL Final Project"
python train.py --model mobilenet_v2 --split splits/driverwise.csv --output-dir "/content/drive/MyDrive/DL Final Project"
python train.py --model mobilenet_v2 --split splits/driverwise.csv --no-frozen --output-dir "/content/drive/MyDrive/DL Final Project"
```

Shared settings: AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, batch 32, up to 15
epochs (`--epochs`), early stopping with patience 5 (`--patience`). For the transfer models the
default is the frozen-backbone run. `--no-frozen` fine-tunes the whole network, with a backbone
learning rate of 10% of the head learning rate (override with `--backbone-lr`). Use
`--output-dir` on every Colab run so checkpoints and results persist in Google Drive; its
default is the repository directory. One run takes about 45 minutes on a Colab T4.

Notebook `03_transfer_confusion.ipynb` loads the fine-tuned ResNet-18 checkpoint from Drive and
saves its confusion matrix, per-class report and per-image predictions to
`DL Final Project/confusion/`.

Two things to know:

- Call `torch.manual_seed(42)` at the start of training, so the augmentation is the same in
  every run.
- On a Mac, a plain script that uses the loader hangs unless the code is under
  `if __name__ == "__main__":`. Notebooks and Colab are fine. You can also pass
  `num_workers=0`.

To run the tests:

```bash
pytest
```

## Shared rules, so the numbers compare

- **Splits:** only `splits/driverwise.csv` and `splits/random.csv`. Nobody makes their own split.
- **Main number:** test accuracy on the held-out drivers of the driver-wise split. Also report
  macro-F1 and log loss.
- **Input:** 224×224, ImageNet normalisation, the same augmentation for every model.
- **No horizontal flip.** It turns "texting (right)" into "texting (left)" and breaks the labels.
- **Seed:** 42 for every run. Batch size 32 unless the GPU runs out of memory.
- **Storage:** code in this repo; datasets and checkpoints in the shared Drive folder.
- **Colab:** save checkpoints and results to Drive so they persist beyond the runtime session.

## Dataset facts (from `notebooks/00_eda.ipynb`)

- 22,424 images, 10 classes, 26 drivers, all 640×480 RGB.
- Classes are roughly balanced: 1,911 to 2,489 images each.
- Drivers are uneven: 346 to 1,237 images each.
- Every driver has every class, but driver `p072` has only 2 images of `c7` and 6 of `c5`.
