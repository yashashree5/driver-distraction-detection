# Driver Distraction Detection: Random vs. Driver-Wise Evaluation

Can a camera tell whether a driver is texting, on the phone or reaching behind? Many reported
results on the [State Farm Distracted Driver Detection](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection)
dataset say yes, at over 99% accuracy. Those numbers come from random image splits. The images
are video frames, so a random split puts near-copies of each test image in the training set.

This project measures how much that leakage overstates accuracy. We compare a CNN trained from
scratch with ImageNet-pretrained ResNet-18 and MobileNetV2, each frozen or fine-tuned, on two
splits: a random split and a split that holds out whole drivers. Grad-CAM shows where each model
looks, and a small web app classifies and explains any image.

**Team:** Srinidhi Gowda, Yashashree Shinde, Sreeram Achutuni, Saketh Marru. Deep Learning final
project, San José State University.

**Report and slides:** [final report (PDF)](reports/final_report/final_report.pdf) ·
[slides (PPTX)](reports/final_presentation/final_presentation.pptx) ·
[progress report (PDF)](reports/progress_report/progress_report.pdf)

## Key findings

- **A random split makes every model look nearly perfect.** All three models score 99.4–99.7% on a
  random split, and you cannot tell them apart.
- **On drivers the model never saw, accuracy falls by 11 to 22 points.** The from-scratch CNN gains
  the most from leakage (+21.9 points), and fine-tuned ResNet-18 the least (+11.0).
- **Fine-tuning is what makes transfer work.** Fine-tuned ResNet-18 is the best model on unseen
  drivers: 88.4% accuracy, macro-F1 0.883. Frozen ImageNet backbones reach only 42–45%, below the
  from-scratch CNN.
- **Grad-CAM shows the best model looks at the right evidence:** the phone, hands, cup or radio. A
  model trained on the leaky split looks at the same places, but is 100% confident on drivers it has
  seen.

![Test accuracy on the random and driver-wise splits](figures/split_comparison.png)

## Contents

- [Dataset and splits](#dataset-and-splits)
- [Results](#results)
- [Web demo](#web-demo)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [How the experiments are kept comparable](#how-the-experiments-are-kept-comparable)
- [Pipeline checks](#pipeline-checks)
- [Limitations](#limitations)

## Dataset and splits

22,424 labeled 640×480 RGB images of 26 drivers (346 to 1,237 images each), in 10 classes of
1,911 to 2,489 images each. Every driver has every class, although driver `p072` has only 2 images
of c7 and 6 of c5.

| Label | Behaviour | Label | Behaviour |
|---|---|---|---|
| c0 | safe driving | c5 | operating radio |
| c1 | texting (right) | c6 | drinking |
| c2 | phone call (right) | c7 | reaching behind |
| c3 | texting (left) | c8 | hair and makeup |
| c4 | phone call (left) | c9 | talking to passenger |

![One example per class](figures/eda_class_samples.png)

Two fixed split files, with the same sizes (15,568 train, 3,414 validation, 3,442 test):

- **`splits/driverwise.csv`:** 18 drivers in training, 4 in validation (p021, p035, p041, p045) and
  4 in test (p024, p042, p047, p050). No driver appears in two parts. The held-out drivers were
  chosen from 2,000 random draws to match the class mix, without using any model output.
- **`splits/random.csv`:** stratified by class, so all 26 drivers appear in every part.

See [splits/README.md](splits/README.md) for how they were built.

## Results

All runs use seed 42, one run per model. The best epoch is chosen on validation accuracy. Numbers
are copied from [`results/`](results/).

### Experiments 1 and 2: models on unseen drivers

Driver-wise split.

| Model | Trainable params | Best epoch | Val acc | Test acc | Test macro-F1 | Test log loss |
|---|---|---|---|---|---|---|
| Baseline CNN (from scratch) | 1,175,786 | 10 / 15 | 0.877 | 0.777 | 0.781 | 0.685 |
| ResNet-18, frozen backbone | 5,130 | 9 / 14 | 0.551 | 0.446 | 0.433 | 1.704 |
| **ResNet-18, fine-tuned** | 11,181,642 | 14 / 15 | **0.941** | **0.884** | **0.883** | **0.553** |
| MobileNetV2, frozen backbone | 12,810 | 13 / 15 | 0.590 | 0.422 | 0.393 | 1.732 |
| MobileNetV2, fine-tuned | 2,236,682 | 9 / 14 | 0.903 | 0.800 ¹ | 0.808 | 0.779 |

¹ A summary table in `02_transfer_learning.ipynb` shows 0.770 for this run. Drive holds 11 copies of
this checkpoint, scoring 0.838 to 0.919 on validation, so the two numbers most likely come from
different copies.

![Train and validation accuracy per epoch](figures/driverwise_curves.png)

- Frozen backbones fit the training drivers (83–85% train accuracy) but stay at 55–59% on new ones,
  so ImageNet features alone do not separate these postures.
- Every model scores 6–17 points lower on the test drivers than on the validation drivers. With
  only four drivers per part, which drivers are held out matters a lot.

### Experiment 3: random split vs. driver-wise split

The same models and settings, trained on `splits/random.csv`. Inflation is random-split test
accuracy minus driver-wise test accuracy.

| Model | Driver-wise test acc | Random test acc | Inflation |
|---|---|---|---|
| Baseline CNN | 0.777 | 0.996 | +21.9 pts |
| ResNet-18, fine-tuned | 0.884 | 0.994 | +11.0 pts |
| MobileNetV2, fine-tuned | 0.800 | 0.997 | +19.7 pts |

The from-scratch CNN gains the most, which fits it memorising drivers and scenery rather than
learning the posture. Leakage also makes training look easy: random-split ResNet-18 peaked at epoch
3 and stopped early at epoch 8. The frozen models were not rerun on the random split.

### Error analysis

![Confusion matrix of fine-tuned ResNet-18 on the validation drivers](figures/resnet18_fine_tuned_driverwise_val_confusion.png)

- **Fine-tuned ResNet-18 (validation drivers):** the weakest classes are c9 talking to passenger
  (F1 0.806), c8 hair and makeup (0.898), c0 safe driving (0.901) and c5 radio (0.902). The most
  common mistakes are c5 → c9 (43 images), c0 → c8 (28), c9 → c0 (21) and c9 → c7 (19). These
  classes share a head turned right with empty hands.
- **Baseline CNN (test drivers):** 83–93% on three drivers but 47.5% on p050. Its weakest class is
  c9 (recall 0.40), mostly confused with c7 and c8.

### Experiment 4: Grad-CAM

[`gradcam.py`](gradcam.py) computes Grad-CAM on the last convolutional stage of each model:
the baseline's last conv block (14×14), ResNet-18's `layer4` (7×7) and MobileNetV2's last feature
block (7×7). It takes gradients with respect to the activations only, so the weights are never
changed.

![Grad-CAM on one unseen-driver test image per class](figures/gradcam_comparison.png)

*Each group of three: the image, fine-tuned ResNet-18 trained on the driver-wise split, and the
same model trained on the random split.*

- **The driver-wise model looks at the evidence:** the phone and hands for texting, the hand at the
  head for a phone call, the cup for drinking, the dashboard for the radio. Its least confident
  answers, c4 phone call (left) at 50% and c8 hair and makeup at 55%, have the heatmap on the arm
  and wheel.
- **The random-split model looks at the same places,** with 99–100% confidence, because it trained
  on these drivers.

To put a number on it, the **driver share** is the fraction of the heatmap inside a box around the
driver. It is measured on 300 test images per model, and an even spread would score 0.503.

| ResNet-18 fine-tuned | Accuracy | All | Correct | Wrong |
|---|---|---|---|---|
| Driver-wise split | 0.863 | 0.694 | 0.694 | 0.688 |
| Random split | 1.000 | 0.687 | 0.687 | – |

The two models are nearly equal, so leakage shows up as overconfidence on familiar drivers, not as
attention to the background. Caveats:

- The baseline is missing because its checkpoint is not in the team's Drive folder.
- The Drive copy of the driver-wise ResNet-18 scores 0.877 on test, not the recorded 0.884. It is a
  different saved copy from the same run.
- The driver box cuts off the hands on the wheel and the radio, so texting (0.53–0.57) and radio
  (0.56) get the lowest share.

### Speed

CPU inference at batch size 1 (Colab, 2 threads): MobileNetV2 34.9 ms, ResNet-18 82.3 ms and the
baseline 158.9 ms per image. The baseline is slowest despite having the fewest parameters: it keeps
full-resolution convolutions until its first pooling layer, about 2.6 billion multiply-adds per
image against 1.8 billion for ResNet-18.

## Web demo

[`app/`](app/) is a local web page for trying the models. Drop in, choose or paste a
dashboard-camera image, and it shows:

- the predicted behaviour, a "distracted" or "attentive" label, and the model's confidence for
  this image (not its accuracy);
- all 10 class probabilities, sorted;
- the Grad-CAM heatmap over the image, with original, overlay and heatmap views and an opacity
  slider.

Click any class to see what in the image supports it. A menu switches between models and shows
each one's recorded accuracy on unseen drivers.

![The web demo on an unseen test driver](figures/demo_main.png)

It is wrong too, sometimes confidently. Here a test driver talking to the passenger is predicted
as "hair and makeup" at 89.1%; clicking the true class shows its evidence is the turned head:

![A confident mistake, with the heatmap for the true class](figures/demo_target.png)

```bash
pip install -r requirements.txt
python app/server.py                                    # reads checkpoints from ./checkpoints
python app/server.py --checkpoint-dir /path/to/checkpoints
```

Then open http://127.0.0.1:8000. Any `<tag>.pt` written by `train.py` is picked up. Drive copies
with a `(1)` suffix are ignored. It uses CUDA or Apple MPS if present, otherwise the CPU. Images of
the test drivers (p024, p042, p047, p050) are good inputs, since no driver-wise model trained on
them.

## Quick start

```bash
git clone https://github.com/yashashree5/driver-distraction-detection.git
cd driver-distraction-detection
pip install -r requirements.txt
pytest                                   # 94 tests; 1 skips without the dataset
```

### Data

The dataset is not in the repo. Download the labeled training images from
[Kaggle](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data) (team
members: `DL Final Project/data/statefarm_train.zip` in the shared Drive) and unzip into `data/`:

```
data/
├── driver_imgs_list.csv        subject, classname, img
└── imgs/train/c0 ... c9/       22,424 images, 640×480
```

On Colab, unzip onto the local disk. It is much faster than reading 22,424 small files from Drive.

```python
from google.colab import drive
drive.mount("/content/drive")
!git clone https://github.com/yashashree5/driver-distraction-detection.git
%cd driver-distraction-detection
!pip install -q -r requirements.txt
!unzip -q "/content/drive/MyDrive/DL Final Project/data/statefarm_train.zip" -d data
```

### Train

`train.py` trains one model, keeps the epoch with the best validation accuracy, and writes
`checkpoints/<tag>.pt` and `results/<tag>.json` under `--output-dir`. One run takes about 45 minutes
on a Colab T4.

```bash
# Experiment 1: baseline
python train.py --model baseline --split splits/driverwise.csv

# Experiment 2: transfer learning (frozen is the default; --no-frozen fine-tunes every layer)
python train.py --model resnet18     --split splits/driverwise.csv
python train.py --model resnet18     --split splits/driverwise.csv --no-frozen
python train.py --model mobilenet_v2 --split splits/driverwise.csv
python train.py --model mobilenet_v2 --split splits/driverwise.csv --no-frozen

# Experiment 3: the same models on the random split
python train.py --model baseline     --split splits/random.csv
python train.py --model resnet18     --split splits/random.csv --no-frozen
python train.py --model mobilenet_v2 --split splits/random.csv --no-frozen
```

On Colab, add `--output-dir "/content/drive/MyDrive/DL Final Project"` so checkpoints outlive the
session. On a Mac, scripts that use the data loader must run under `if __name__ == "__main__":`, or
pass `num_workers=0`.

### Use the data loaders in your own code

`data.py` already resizes to 224×224, normalises and augments, so do not add your own transforms.

```python
from data import make_loaders

loaders = make_loaders("splits/driverwise.csv", data_dir="data")
for images, labels in loaders["train"]:
    ...  # images: (32, 3, 224, 224), labels: (32,)
```

### Grad-CAM

```python
from gradcam import GradCAM, load_checkpoint, preprocess, overlay

model, arch = load_checkpoint("checkpoints/resnet18_fine_tuned_driverwise.pt")
cam = GradCAM(model, arch)
result = cam(preprocess(image))          # explains the predicted class; cam(x, 3) explains c3
overlay(image, result.heatmap).save("cam.png")
```

To draw the figures for the test drivers (one correct and one wrong example per class, plus a
side-by-side comparison when several checkpoints are given):

```bash
python gradcam.py --checkpoint checkpoints/resnet18_fine_tuned_driverwise.pt \
                  --checkpoint checkpoints/resnet18_fine_tuned_random.pt
```

[`notebooks/06_gradcam.ipynb`](notebooks/06_gradcam.ipynb) does the same on Colab and also
computes the driver share.

## Repository layout

```
.
├── data.py            dataset, transforms, data loaders
├── make_splits.py     builds the two split files
├── models.py          baseline CNN, ResNet-18, MobileNetV2, size and latency helpers
├── train.py           training loop and command line
├── eval.py            metrics, per-class report, per-driver accuracy, confusion matrix
├── gradcam.py         Grad-CAM, checkpoint loading, figures
├── app/               web demo (FastAPI server + HTML/CSS/JS page)
├── splits/            driverwise.csv, random.csv
├── notebooks/
│   ├── 00_eda.ipynb                  dataset exploration
│   ├── 01_baseline_cnn.ipynb         Experiment 1
│   ├── 02_transfer_learning.ipynb    Experiment 2 (Colab)
│   ├── 03_transfer_confusion.ipynb   confusion matrix for fine-tuned ResNet-18 (Colab)
│   ├── 04_random_vs_driverwise.ipynb Experiment 3 (Colab)
│   ├── 05_progress_checks.ipynb      pipeline and checkpoint checks, no training (Colab)
│   └── 06_gradcam.ipynb              Experiment 4: Grad-CAM (Colab)
├── results/           one JSON per run: settings, per-epoch history, test metrics
├── figures/           every plot in the README, report and slides
├── reports/           progress report, final report, final slides
├── tests/             unit tests (pytest)
├── data/              not in git: the dataset
└── checkpoints/       not in git: trained models (team Drive folder)
```

## How the experiments are kept comparable

- **Two split files only:** `splits/driverwise.csv` and `splits/random.csv`.
- **One preprocessing:** 224×224, ImageNet normalisation, and the same augmentation for every model:
  random resized crop (scale 0.8–1.0), ±10° rotation, colour jitter 0.2.
- **No horizontal flips,** because a flip turns "texting (right)" into "texting (left)".
- **One recipe:** AdamW (learning rate 1e-3, weight decay 1e-4), cosine schedule, batch 32, up to 15
  epochs, early stopping with patience 5 on validation accuracy. Fine-tuned backbones train at 10% of
  the head's learning rate.
- **Seed 42** for every run. No hyperparameters were tuned.
- **Model selection on validation only.** The headline number is test accuracy on the held-out
  drivers, with macro-F1 and log loss alongside.

## Pipeline checks

[`notebooks/05_progress_checks.ipynb`](notebooks/05_progress_checks.ipynb) re-checks the data and
the saved checkpoints without training and without touching the test split.

- Both split files hold all 22,424 images exactly once, and the driver-wise parts share no driver.
- Every image decodes as 640×480 RGB, and no two files are byte-identical.
- A training batch has shape `(32, 3, 224, 224)`, values within the normalised range (−2.118 to
  2.640) and labels 0–9.
- The untrained baseline's loss is 2.303, exactly ln 10, and the baseline can memorise 32 images to
  100% accuracy, so gradients reach every layer.
- Validation accuracy recomputed from the checkpoints matches the result files, cross-checked
  against scikit-learn.

## Limitations

- **One seed, one driver partition.** Differences of a few points between models may not hold up.
  The 11–22 point leakage gap is far larger than this noise.
- **Four drivers per held-out part.** Validation and test drivers disagree by 6–17 points.
- **Coarse heatmaps.** Grad-CAM works from 7×7 maps, and the driver box is a rectangle, not a
  segmentation.
- **One camera, one car type.** The models are untested on other vehicles or camera positions. This is
  a course project, not a safety system.

## Acknowledgements

Dataset: State Farm, via Kaggle. Models and weights: PyTorch and torchvision. Grad-CAM: Selvaraju
et al., ICCV 2017. We used Claude (Anthropic) to help write parts of the code and documentation. The
final report's Assistance Disclosure gives details.
