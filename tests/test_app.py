import io
import json

import pytest
import torch
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from app.server import create_app  # noqa: E402
from models import build_model  # noqa: E402


@pytest.fixture
def client(tmp_path):
    torch.manual_seed(0)
    torch.save(build_model("baseline").state_dict(), tmp_path / "baseline_driverwise.pt")
    torch.save(build_model("resnet18", pretrained=False).state_dict(), tmp_path / "resnet18_fine_tuned_driverwise.pt")
    (tmp_path / "resnet18_fine_tuned_driverwise (1).pt").write_bytes(b"a Drive duplicate, must be skipped")
    (tmp_path / "notes.pt").write_bytes(b"not a model")
    return TestClient(create_app(tmp_path, device="cpu"))


def jpeg(size=(640, 480)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (90, 120, 150)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_info_lists_only_real_checkpoints(client):
    info = client.get("/api/info").json()
    assert [c["code"] for c in info["classes"]] == [f"c{i}" for i in range(10)]
    tags = [m["tag"] for m in info["models"]]
    assert sorted(tags) == ["baseline_driverwise", "resnet18_fine_tuned_driverwise"]
    resnet = next(m for m in info["models"] if m["arch"] == "resnet18")
    assert resnet["name"] == "ResNet-18, fine-tuned"
    assert resnet["split"] == "driver-wise split"
    # recorded metrics come from results/<tag>.json in the repo
    recorded = json.load(open("results/resnet18_fine_tuned_driverwise.json"))["test"]["accuracy"]
    assert resnet["test_accuracy"] == pytest.approx(recorded)
    assert tags[0] == "resnet18_fine_tuned_driverwise"  # best driver-wise model first


def test_predict_returns_probabilities_and_heatmap(client):
    response = client.post("/api/predict", data={"model": "baseline_driverwise"},
                           files={"image": ("frame.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1, abs=1e-4)
    assert body["ranking"][0] == body["predicted"] == body["target"]
    assert body["heatmap"].startswith("data:image/png;base64,")
    assert (body["width"], body["height"]) == (640, 480)


def test_predict_explains_a_chosen_class(client):
    response = client.post("/api/predict", data={"model": "resnet18_fine_tuned_driverwise", "target": "7"},
                           files={"image": ("frame.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 200, response.text
    assert response.json()["target"] == 7


def test_large_images_are_shrunk(client):
    response = client.post("/api/predict", data={"model": "baseline_driverwise"},
                           files={"image": ("big.jpg", jpeg((3000, 2000)), "image/jpeg")})
    assert max(response.json()["width"], response.json()["height"]) <= 1024


@pytest.mark.parametrize("data, payload, status", [
    ({"model": "baseline_driverwise"}, b"not an image", 400),
    ({"model": "does_not_exist"}, None, 404),
    ({"model": "baseline_driverwise", "target": "12"}, None, 400),
])
def test_bad_requests(client, data, payload, status):
    response = client.post("/api/predict", data=data,
                           files={"image": ("x.jpg", payload or jpeg(), "image/jpeg")})
    assert response.status_code == status


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Driver Distraction Detection" in response.text
    assert client.get("/static/app.js").status_code == 200
