"""Grad-CAM heatmaps (Experiment 4).

Grad-CAM (Selvaraju et al., 2017) shows which part of the image a CNN used for a
prediction. It takes the activations of the last convolutional layer, weights each
channel by the average gradient of the class score with respect to that channel, sums
the channels and keeps the positive part. The result is upsampled to the image size.

    from gradcam import GradCAM, load_checkpoint, preprocess
    model, arch = load_checkpoint("checkpoints/resnet18_fine_tuned_driverwise.pt")
    cam = GradCAM(model, arch)
    result = cam(preprocess(pil_image))       # explain the predicted class
    result = cam(preprocess(pil_image), 3)    # explain class c3 instead
    result.heatmap                            # (224, 224) numpy array in [0, 1]

From the command line, to make the report figures from the test drivers:

    python gradcam.py --checkpoint checkpoints/resnet18_fine_tuned_driverwise.pt
    python gradcam.py --checkpoint checkpoints/baseline_driverwise.pt \
                      --checkpoint checkpoints/resnet18_fine_tuned_driverwise.pt \
                      --checkpoint checkpoints/resnet18_fine_tuned_random.pt

Each checkpoint gets a grid with one correctly and one wrongly classified test image per
class (figures/gradcam_<tag>.png). With more than one checkpoint, a side-by-side
comparison of the models on the same images is also saved (figures/gradcam_comparison.png).
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from data import CLASS_NAMES, build_transforms
from models import build_model

ARCHITECTURES = ("baseline", "resnet18", "mobilenet_v2")


def target_layer(model: nn.Module, arch: str) -> nn.Module:
    """The last convolutional stage of each model, where Grad-CAM is computed.

    All three have a 7x7 or 14x14 map there, the last place that still has spatial detail.
    """
    if arch == "baseline":
        return model.features[-1]           # last conv block, 256 x 14 x 14
    if arch == "resnet18":
        return model.backbone.layer4        # 512 x 7 x 7
    if arch in ("mobilenet_v2", "mobilenet"):
        return model.backbone.features[-1]  # 1280 x 7 x 7
    raise ValueError(f"unknown architecture '{arch}', choose from {ARCHITECTURES}")


def arch_from_tag(tag: str) -> str:
    """'resnet18_fine_tuned_driverwise' -> 'resnet18'. Tags are the names train.py gives."""
    for arch in sorted(ARCHITECTURES, key=len, reverse=True):
        if tag.startswith(arch):
            return arch
    if tag.startswith("mobilenet"):
        return "mobilenet_v2"
    raise ValueError(f"cannot tell the model from the checkpoint name '{tag}'")


def checkpoint_tag(path: str | Path) -> str:
    """Checkpoint file name without the extension and without a Drive copy suffix like ' (1)' or '(4)'."""
    return re.sub(r"\s*\(\d+\)$", "", Path(path).stem)


def load_checkpoint(
    path: str | Path, arch: str | None = None, device: str | torch.device = "cpu"
) -> tuple[nn.Module, str]:
    """Build the right model for a train.py checkpoint and load its weights. Returns (model, arch)."""
    arch = arch or arch_from_tag(checkpoint_tag(path))
    kwargs = {} if arch == "baseline" else {"pretrained": False, "frozen": False}
    model = build_model(arch, **kwargs)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), arch


_EVAL_TRANSFORM = build_transforms(train=False)


def preprocess(image: Image.Image) -> torch.Tensor:
    """PIL image -> (1, 3, 224, 224) tensor, with exactly the test-time transform from data.py."""
    return _EVAL_TRANSFORM(image.convert("RGB")).unsqueeze(0)


@dataclass
class CAMResult:
    heatmap: np.ndarray        # (H, W) float32 in [0, 1], at the input resolution
    probabilities: np.ndarray  # (10,) softmax over the classes
    predicted: int             # argmax class
    target: int                # class the heatmap explains


class GradCAM:
    """Grad-CAM for one model. Hooks stay on the target layer until `remove()` is called."""

    def __init__(self, model: nn.Module, arch: str) -> None:
        self.model = model.eval()
        self._activations: torch.Tensor | None = None
        self._handle = target_layer(model, arch).register_forward_hook(self._save)

    def _save(self, module, inputs, output: torch.Tensor) -> None:
        self._activations = output

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, image: torch.Tensor, target: int | None = None) -> CAMResult:
        """Explain one preprocessed image of shape (1, 3, H, W)."""
        if image.dim() != 4 or image.shape[0] != 1:
            raise ValueError(f"expected one image of shape (1, 3, H, W), got {tuple(image.shape)}")
        parameter = next(self.model.parameters(), None)
        device = parameter.device if parameter is not None else image.device
        # A gradient on the input makes every activation track gradients, even in a frozen backbone.
        image = image.to(device).requires_grad_(True)
        self._activations = None

        with torch.enable_grad():
            logits = self.model(image)
            probabilities = torch.softmax(logits, dim=1)[0]
            predicted = int(probabilities.argmax())
            target = predicted if target is None else int(target)
            if not 0 <= target < logits.shape[1]:
                raise ValueError(f"target class must be in 0..{logits.shape[1] - 1}, got {target}")
            # Gradient with respect to the activations only: the weights' .grad is never touched.
            (gradients,) = torch.autograd.grad(logits[0, target], self._activations)

        activations, gradients = self._activations[0].detach(), gradients[0]
        weights = gradients.mean(dim=(1, 2), keepdim=True)          # one weight per channel
        cam = torch.relu((weights * activations).sum(dim=0))         # (h, w)
        cam = nn.functional.interpolate(cam[None, None], size=image.shape[-2:],
                                        mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return CAMResult(
            heatmap=cam.cpu().numpy().astype(np.float32),
            probabilities=probabilities.detach().cpu().numpy(),
            predicted=predicted,
            target=target,
        )


def colorize(heatmap: np.ndarray, size: tuple[int, int] | None = None, cmap: str = "jet") -> Image.Image:
    """Heatmap in [0, 1] -> RGB image with a colour map, optionally resized to (width, height)."""
    import matplotlib

    rgb = (matplotlib.colormaps[cmap](heatmap)[..., :3] * 255).astype(np.uint8)
    image = Image.fromarray(rgb)
    return image.resize(size, Image.BILINEAR) if size else image


def overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45, cmap: str = "jet") -> Image.Image:
    """Blend the coloured heatmap on top of the original image, at the original image size."""
    image = image.convert("RGB")
    return Image.blend(image, colorize(heatmap, image.size, cmap), alpha)


# ---------------------------------------------------------------- report figures


def pick_examples(y_true: np.ndarray, y_pred: np.ndarray, seed: int = 42) -> list[tuple[int, int | None, int | None]]:
    """For each class, the index of one correct and one wrong prediction (None if there is none)."""
    rng = np.random.default_rng(seed)
    picks = []
    for label in range(len(CLASS_NAMES)):
        correct = np.flatnonzero((y_true == label) & (y_pred == label))
        wrong = np.flatnonzero((y_true == label) & (y_pred != label))
        picks.append((
            label,
            int(rng.choice(correct)) if len(correct) else None,
            int(rng.choice(wrong)) if len(wrong) else None,
        ))
    return picks


def _show(ax, image: Image.Image, cam: CAMResult, true_label: int) -> None:
    ax.imshow(overlay(image, cam.heatmap))
    ok = cam.predicted == true_label
    ax.set_title(f"pred c{cam.predicted} {CLASS_NAMES[cam.predicted]}\n"
                 f"{cam.probabilities[cam.predicted]:.0%}",
                 fontsize=7, color="#1a7f37" if ok else "#cf222e")
    ax.axis("off")


def predict_all(model: nn.Module, dataset, device) -> np.ndarray:
    from torch.utils.data import DataLoader

    preds = []
    with torch.no_grad():
        for images, _ in DataLoader(dataset, batch_size=64, num_workers=0):
            preds.append(model(images.to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def class_grid(model, arch, dataset, y_pred, path, title: str, seed: int = 42):
    """Two columns per class: a correct and a wrong test prediction, with their Grad-CAM."""
    import matplotlib.pyplot as plt

    y_true = np.asarray(dataset.labels)
    cam = GradCAM(model, arch)
    fig, axes = plt.subplots(len(CLASS_NAMES), 2, figsize=(5.2, 2.0 * len(CLASS_NAMES)))
    for label, right, wrong in pick_examples(y_true, y_pred, seed):
        for col, index in enumerate((right, wrong)):
            ax = axes[label, col]
            if index is None:
                ax.text(0.5, 0.5, "none", ha="center", va="center", fontsize=8)
                ax.axis("off")
                continue
            with Image.open(dataset.paths[index]) as image:
                image = image.convert("RGB")
            _show(ax, image, cam(preprocess(image)), label)
        axes[label, 0].text(-0.08, 0.5, f"c{label}\n{CLASS_NAMES[label]}", transform=axes[label, 0].transAxes,
                            ha="right", va="center", fontsize=8)
    cam.remove()
    axes[0, 0].set_title("correct\n" + axes[0, 0].get_title(), fontsize=7, color=axes[0, 0].title.get_color())
    axes[0, 1].set_title("wrong\n" + axes[0, 1].get_title(), fontsize=7, color=axes[0, 1].title.get_color())
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def comparison_grid(models: list[tuple[str, nn.Module, str]], dataset, path, seed: int = 42):
    """The same test image per class (one row each), with every model's Grad-CAM in a column."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    y_true = np.asarray(dataset.labels)
    indices = [int(rng.choice(np.flatnonzero(y_true == label))) for label in range(len(CLASS_NAMES))]
    cams = [(tag, GradCAM(model, arch)) for tag, model, arch in models]
    fig, axes = plt.subplots(len(indices), len(cams) + 1, figsize=(2.3 * (len(cams) + 1), 2.0 * len(indices)))
    for row, index in enumerate(indices):
        with Image.open(dataset.paths[index]) as image:
            image = image.convert("RGB")
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"true c{y_true[index]} {CLASS_NAMES[y_true[index]]}", fontsize=7)
        axes[row, 0].axis("off")
        for col, (tag, cam) in enumerate(cams, start=1):
            _show(axes[row, col], image, cam(preprocess(image)), int(y_true[index]))
    for col, (tag, cam) in enumerate(cams, start=1):
        axes[0, col].set_title(f"{tag}\n" + axes[0, col].get_title(), fontsize=7, color=axes[0, col].title.get_color())
        cam.remove()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    from data import DriverDataset

    parser = argparse.ArgumentParser(description="Grad-CAM figures for the test drivers (Experiment 4)")
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="a train.py checkpoint; repeat to compare several models")
    parser.add_argument("--split", default="splits/driverwise.csv",
                        help="which test images to explain (keep driverwise: unseen drivers)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = DriverDataset(args.split, "test", args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    loaded = []
    for checkpoint in args.checkpoint:
        model, arch = load_checkpoint(checkpoint, device=device)
        tag = checkpoint_tag(checkpoint)
        y_pred = predict_all(model, dataset, device)
        accuracy = float((y_pred == np.asarray(dataset.labels)).mean())
        print(f"{tag}: test accuracy {accuracy:.4f} on {len(dataset)} images")
        path = out / f"gradcam_{tag}.png"
        class_grid(model, arch, dataset, y_pred, path, f"Grad-CAM, {tag} (test acc {accuracy:.3f})", args.seed)
        print("saved", path)
        loaded.append((tag, model, arch))

    if len(loaded) > 1:
        path = out / "gradcam_comparison.png"
        comparison_grid(loaded, dataset, path, args.seed)
        print("saved", path)


if __name__ == "__main__":
    main()
