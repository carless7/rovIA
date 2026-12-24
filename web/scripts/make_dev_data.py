"""Made-up photos and a toy model, so the web app can be developed and tested without the real data.

Run from the repository root: .venv/Scripts/python web/scripts/make_dev_data.py
The files follow docs/contract.md. They are never copied to the production build.
"""

import json
from pathlib import Path

import numpy as np
import onnx
from rovia.planner import OUT, estimate_horizon
from rovia.synthetic import smooth_noise, terrain
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

HERE = Path(__file__).parent.parent / "dev-data"
SIZE = 512
ITEMS = [
    ("dev-001", 0, 25, "Curiosity", "success", True),
    ("dev-002", 11, 18, "Curiosity", "success", True),
    ("dev-003", 5, 14, "Curiosity", "failure", True),
    ("dev-004", 7, 30, "Opportunity", "other_rover", True),
    ("dev-005", 9, 10, "Curiosity", "success", False),
]


def save(name: str, values: np.ndarray) -> None:
    path = HERE / "gallery" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values.astype(np.uint8)).save(path)


def toy_model() -> onnx.ModelProto:
    """Tells the invented classes apart by their grey level: each logit is a line, so the argmax is the nearest level."""
    levels, sharpness = np.array([0.45, 0.62, 0.36, 0.22]), 160.0
    weight = np.append(2 * sharpness * levels, 60.0).reshape(5, 1, 1, 1).astype(np.float32)
    bias = np.append(-sharpness * levels**2, -60.0 * 0.74).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("AveragePool", ["image"], ["soft"], kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
            helper.make_node("Conv", ["soft", "weight", "bias"], ["logits"], kernel_shape=[1, 1]),
        ],
        "toy",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, SIZE, SIZE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 5, SIZE, SIZE])],
        [numpy_helper.from_array(weight, "weight"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def main() -> None:
    items = []
    for name, seed, rocks, rover, kind, labelled in ITEMS:
        image, truth = terrain(seed, SIZE, rocks)
        rng = np.random.default_rng(seed + 100)
        doubt = smooth_noise(rng, SIZE, 7) ** (1.2 if kind == "success" else 0.7)
        confidence = np.clip(1.02 - 0.75 * doubt, 0.27, 1)
        prediction = truth.copy()
        prediction[(confidence < 0.45) & (truth != OUT)] = rng.integers(0, 3)
        grey = (image * 31).round() * 8  # few levels, so that the files stay small
        save(f"{name}/image.jpg", grey)
        save(f"{name}/input.png", grey)
        save(f"{name}/prediction.png", prediction)
        save(f"{name}/confidence.png", (confidence * 255).round())
        item = {
            "id": name,
            "rover": rover,
            "source": "synthetic terrain",
            "split": "test",
            "kind": kind,
            "horizon": estimate_horizon(prediction),
            "title": {"en": f"Invented terrain {seed}", "ca": f"Terreny inventat {seed}"},
            "note": {"en": "Made up to test the app.", "ca": "Inventat per provar l'aplicació."},
            **{key: f"{name}/{key}.png" for key in ("input", "prediction", "confidence")},
            "image": f"{name}/image.jpg",
        }
        if labelled:
            label = np.where((smooth_noise(rng, SIZE, 9) > 0.7) | (truth == OUT), 255, truth)
            save(f"{name}/label.png", label)
            item |= {"label": f"{name}/label.png", "scores": {"accuracy": 0.5, "miou": 0.5}}
        items.append(item)

    def write(name: str, value: dict) -> None:
        (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    write("gallery/gallery.json", {"size": SIZE, "items": items})
    write("results.json", {"final": False, "test_images": 0, "models": [], "deployment": []})
    (HERE / "model").mkdir(exist_ok=True)
    data = toy_model().SerializeToString()
    (HERE / "model" / "rovia.onnx").write_bytes(data)
    shape = {"type": "float32"}
    write(
        "model/model.json",
        {
            "version": "toy",
            "file": "rovia.onnx",
            "bytes": len(data),
            "input": {"name": "image", "shape": [1, 1, SIZE, SIZE], **shape, "range": [0, 1]},
            "output": {"name": "logits", "shape": [1, 5, SIZE, SIZE], **shape},
            "camera": {"height_m": 2.0, "fov_deg": 45.0},
            "trained": False,
        },
    )


if __name__ == "__main__":
    main()
