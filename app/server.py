"""Web demo: upload a dashboard-camera image, get the predicted behaviour and its Grad-CAM.

Run from the repository root:

    pip install -r requirements.txt
    python app/server.py                                  # looks in ./checkpoints
    python app/server.py --checkpoint-dir "/path/to/DL Final Project/checkpoints"

then open http://127.0.0.1:8000. Any `<tag>.pt` written by train.py is picked up
(baseline_driverwise.pt, resnet18_fine_tuned_driverwise.pt, ...). Drive copies with a
"(1)" suffix are skipped, the same rule as notebook 05.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from data import CLASS_NAMES  # noqa: E402
from gradcam import GradCAM, arch_from_tag, checkpoint_tag, colorize, load_checkpoint, preprocess  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_SIDE = 1024  # larger uploads are shrunk before the heatmap is drawn on them

ARCH_NAMES = {"baseline": "Baseline CNN", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}


def describe(tag: str) -> dict:
    """Human-readable name and recorded test metrics for a checkpoint tag."""
    arch = arch_from_tag(tag)
    rest = tag[len(arch):].strip("_")
    variant = "fine-tuned" if "fine_tuned" in rest else "frozen" if "frozen" in rest else "from scratch"
    split = "random split" if rest.endswith("random") else "driver-wise split" if rest.endswith("driverwise") else ""
    info = {"tag": tag, "arch": arch, "name": f"{ARCH_NAMES.get(arch, arch)}, {variant}",
            "split": split, "test_accuracy": None, "macro_f1": None}
    result_file = ROOT / "results" / f"{tag}.json"
    if result_file.exists():
        test = json.loads(result_file.read_text()).get("test", {})
        info["test_accuracy"] = test.get("accuracy")
        info["macro_f1"] = test.get("macro_f1")
    return info


class Registry:
    """Finds checkpoints on disk and keeps loaded models in memory."""

    def __init__(self, checkpoint_dir: Path, device: str) -> None:
        self.dir = checkpoint_dir
        self.device = device
        self._loaded: dict[str, GradCAM] = {}
        self.lock = threading.Lock()  # Grad-CAM hooks keep state, so one request per model at a time

    def available(self) -> dict[str, Path]:
        found = {}
        if self.dir.is_dir():
            for path in sorted(self.dir.glob("*.pt")):
                if checkpoint_tag(path) != path.stem:  # a Drive duplicate such as "x (1).pt"
                    continue
                try:
                    arch_from_tag(path.stem)
                except ValueError:
                    continue
                found[path.stem] = path
        return found

    def models(self) -> list[dict]:
        entries = [describe(tag) for tag in self.available()]
        # driver-wise first (honest numbers), then by recorded test accuracy
        return sorted(entries, key=lambda m: (m["split"] != "driver-wise split", -(m["test_accuracy"] or 0)))

    def get(self, tag: str) -> GradCAM:
        if tag not in self._loaded:
            path = self.available().get(tag)
            if path is None:
                raise HTTPException(404, f"no checkpoint named '{tag}' in {self.dir}")
            model, arch = load_checkpoint(path, device=self.device)
            self._loaded[tag] = GradCAM(model, arch)
        return self._loaded[tag]


def png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def create_app(checkpoint_dir: str | Path | None = None, device: str | None = None) -> FastAPI:
    checkpoint_dir = Path(checkpoint_dir or os.environ.get("CHECKPOINT_DIR", ROOT / "checkpoints"))
    registry = Registry(checkpoint_dir, device or pick_device())
    app = FastAPI(title="Driver Distraction Detection")

    @app.get("/api/info")
    def info() -> dict:
        return {
            "classes": [{"id": i, "code": f"c{i}", "name": n} for i, n in enumerate(CLASS_NAMES)],
            "models": registry.models(),
            "checkpoint_dir": str(registry.dir),
            "device": registry.device,
        }

    @app.post("/api/predict")
    def predict(
        image: UploadFile = File(...),
        model: str = Form(...),
        target: int | None = Form(None),
    ) -> dict:
        # a plain `def` route: FastAPI runs it in a worker thread, so the model call does not block the server
        raw = image.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "image is larger than 15 MB")
        try:
            with Image.open(io.BytesIO(raw)) as opened:
                picture = opened.convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "that file is not an image the server can read")
        picture.thumbnail((MAX_SIDE, MAX_SIDE))
        if target is not None and not 0 <= target < len(CLASS_NAMES):
            raise HTTPException(400, f"target must be between 0 and {len(CLASS_NAMES) - 1}")

        with registry.lock:
            cam = registry.get(model)
            started = time.perf_counter()
            result = cam(preprocess(picture), target)
            elapsed_ms = (time.perf_counter() - started) * 1000

        order = result.probabilities.argsort()[::-1]
        return {
            "model": model,
            "predicted": result.predicted,
            "target": result.target,
            "probabilities": [float(p) for p in result.probabilities],
            "ranking": [int(i) for i in order],
            "heatmap": png_data_url(colorize(result.heatmap, picture.size)),
            "width": picture.width,
            "height": picture.height,
            "elapsed_ms": round(elapsed_ms, 1),
        }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Driver distraction web demo")
    parser.add_argument("--checkpoint-dir", default=os.environ.get("CHECKPOINT_DIR", str(ROOT / "checkpoints")))
    parser.add_argument("--device", default=None, help="cpu, cuda or mps (default: the best available)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(args.checkpoint_dir, args.device)
    print(f"Checkpoints from {Path(args.checkpoint_dir).resolve()}")
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
