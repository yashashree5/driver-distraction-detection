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
├── splits/            driverwise.csv, random.csv (the only splits anyone uses)
├── notebooks/
│   ├── 00_eda.ipynb                  dataset exploration, writes figures/eda_*.png
│   ├── 01_baseline_cnn.ipynb         Experiment 1
│   ├── 02_transfer_learning.ipynb    Experiment 2 (Colab)
│   ├── 03_transfer_confusion.ipynb   confusion matrix + predictions for fine-tuned ResNet-18 (Colab)
│   └── 04_random_vs_driverwise.ipynb Experiment 3 (Colab)
├── results/           one JSON per run: args, per-epoch history, test metrics
├── figures/           every plot that goes in the slides
├── tests/             unit tests (pytest)
├── data/              NOT in git: the dataset (see below)
└── checkpoints/       NOT in git: saved models live in the shared Drive
```

`gradcam.py` (Experiment 4) has not been added yet.

## Status

| # | Experiment | Status |
|---|---|---|
| 1 | Baseline CNN | Done on the driver-wise split (1 seed) |
| 2 | Transfer learning | All 4 runs done on the driver-wise split (1 seed); confusion matrix for the best model in notebook 03 |
| 3 | Random vs driver-wise split | Baseline and both fine-tuned models done on the random split (1 seed); notebook 04 |
| 4 | Grad-CAM | Not started |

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
