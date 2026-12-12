import numpy as np
import pytest
import torch
from PIL import Image

import gradcam
from models import build_model


def untrained(arch, frozen=False):
    """A model with random weights, so the tests need no checkpoint and no download."""
    if arch == "baseline":
        return build_model("baseline").eval()
    return build_model(arch, pretrained=False, frozen=frozen).eval()


@pytest.fixture
def picture():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))


# naming


@pytest.mark.parametrize("tag, arch", [
    ("baseline_driverwise", "baseline"),
    ("resnet18_fine_tuned_random", "resnet18"),
    ("mobilenet_v2_frozen_driverwise", "mobilenet_v2"),
])
def test_arch_from_tag(tag, arch):
    assert gradcam.arch_from_tag(tag) == arch


def test_arch_from_tag_rejects_unknown_names():
    with pytest.raises(ValueError):
        gradcam.arch_from_tag("vgg16_driverwise")


@pytest.mark.parametrize("name", [
    "resnet18_fine_tuned_driverwise.pt",
    "resnet18_fine_tuned_driverwise (1).pt",
    "resnet18_fine_tuned_driverwise(4).pt",
])
def test_checkpoint_tag_drops_drive_copy_suffix(name):
    assert gradcam.checkpoint_tag(name) == "resnet18_fine_tuned_driverwise"


# Grad-CAM


def test_preprocess_matches_the_eval_transform(picture):
    tensor = gradcam.preprocess(picture)
    assert tensor.shape == (1, 3, 224, 224)
    assert torch.allclose(tensor[0], gradcam.build_transforms(train=False)(picture))


@pytest.mark.parametrize("arch", gradcam.ARCHITECTURES)
def test_heatmap_shape_range_and_probabilities(arch, picture):
    torch.manual_seed(0)
    cam = gradcam.GradCAM(untrained(arch), arch)
    result = cam(gradcam.preprocess(picture))
    assert result.heatmap.shape == (224, 224)
    assert result.heatmap.dtype == np.float32
    assert result.heatmap.min() >= 0 and result.heatmap.max() <= 1
    assert result.probabilities.shape == (10,)
    assert result.probabilities.sum() == pytest.approx(1, abs=1e-5)
    assert result.predicted == int(result.probabilities.argmax())
    assert result.target == result.predicted


def test_target_class_can_be_chosen(picture):
    cam = gradcam.GradCAM(untrained("resnet18"), "resnet18")
    image = gradcam.preprocess(picture)
    other = (cam(image).predicted + 1) % 10
    assert cam(image, other).target == other
    with pytest.raises(ValueError):
        cam(image, 10)


def test_works_with_a_frozen_backbone(picture):
    """Frozen layers do not need gradients for their weights, but Grad-CAM still needs them for activations."""
    cam = gradcam.GradCAM(untrained("mobilenet_v2", frozen=True), "mobilenet_v2")
    result = cam(gradcam.preprocess(picture))
    assert np.isfinite(result.heatmap).all()


def test_heatmap_points_at_the_evidence():
    """Channel 0 is bright top-left, channel 1 bright bottom-right. Class 0 uses only channel 0,
    class 1 only channel 1, so each heatmap must light up its own corner and not the other."""

    class TwoChannels(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = torch.nn.Sequential(torch.nn.Identity())

        def forward(self, x):
            x = self.features(x)
            scores = x.mean(dim=(2, 3))[:, :2]
            return torch.cat([scores, torch.zeros(len(x), 8)], dim=1)

    image = torch.zeros(1, 3, 224, 224)
    image[0, 0, :56, :56] = 1
    image[0, 1, 168:, 168:] = 1
    cam = gradcam.GradCAM(TwoChannels(), "baseline")
    top_left, bottom_right = (slice(None, 56), slice(None, 56)), (slice(168, None), slice(168, None))

    first = cam(image, target=0).heatmap
    assert first[top_left].mean() > 0.9 and first[bottom_right].mean() < 0.1
    second = cam(image, target=1).heatmap
    assert second[bottom_right].mean() > 0.9 and second[top_left].mean() < 0.1


def test_no_gradients_left_on_the_weights(picture):
    model = untrained("baseline")
    gradcam.GradCAM(model, "baseline")(gradcam.preprocess(picture))
    assert all(p.grad is None for p in model.parameters())


def test_remove_detaches_the_hook(picture):
    model = untrained("baseline")
    cam = gradcam.GradCAM(model, "baseline")
    cam.remove()
    model(gradcam.preprocess(picture))
    assert cam._activations is None


# checkpoints and drawing


@pytest.mark.parametrize("arch", gradcam.ARCHITECTURES)
def test_load_checkpoint_round_trip(arch, tmp_path):
    model = untrained(arch)
    path = tmp_path / f"{arch}_fine_tuned_driverwise.pt"
    torch.save(model.state_dict(), path)
    loaded, found_arch = gradcam.load_checkpoint(path)
    assert found_arch == arch
    assert not loaded.training
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-5)


def test_overlay_keeps_the_original_size(picture):
    heatmap = np.linspace(0, 1, 224 * 224, dtype=np.float32).reshape(224, 224)
    assert gradcam.overlay(picture, heatmap).size == picture.size
    assert gradcam.colorize(heatmap, (640, 480)).size == (640, 480)


def test_pick_examples_one_right_and_one_wrong_per_class():
    y_true = np.repeat(np.arange(10), 3)
    y_pred = y_true.copy()
    y_pred[::3] = (y_pred[::3] + 1) % 10   # first image of every class is wrong
    y_pred[y_true == 4] = 4                 # class 4 has no mistakes
    picks = gradcam.pick_examples(y_true, y_pred)
    assert [label for label, _, _ in picks] == list(range(10))
    for label, right, wrong in picks:
        assert y_true[right] == label and y_pred[right] == label
        if label == 4:
            assert wrong is None
        else:
            assert y_true[wrong] == label and y_pred[wrong] != label
