"""Export a checkpoint to ONNX, make smaller versions, and measure size, speed and agreement with PyTorch.

Usage: python scripts/export_onnx.py --checkpoint logs/runs/<name>/best.ckpt --out logs/export
       python scripts/export_onnx.py --untrained mobilenet_v3_large --out logs/export

The exported graph always takes a 512 x 512 grey image between 0 and 1, whatever size the network works at.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn
from torch.nn import functional as F

from rovia.data import MarsData
from rovia.evaluate import SETS, dataset, load
from rovia.metrics import confusion, scores
from rovia.train import LitSegmenter

SIZE = 512


class Exportable(nn.Module):
    def __init__(self, module: LitSegmenter) -> None:
        super().__init__()
        self.model = module.model
        if SIZE % module.hparams.size:
            raise ValueError(f"the working size must divide {SIZE}")
        self.factor = SIZE // module.hparams.size

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.factor > 1:
            image = F.avg_pool2d(image, self.factor)  # the same as "area" resizing when the factor is whole
        logits = self.model(image)
        if self.factor > 1:
            logits = F.interpolate(logits, scale_factor=float(self.factor), mode="bilinear", align_corners=False)
        return logits


def session(path: Path, threads: int = 4) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def photos(count: int, seed: int = 0) -> np.ndarray:
    """Training photos: neither validation nor test may influence the quantisation."""
    data = MarsData()
    data.setup()
    data = data.train_set
    rows = np.random.default_rng(seed).choice(len(data), count, replace=False)
    return np.stack([data[int(i)][0].numpy() for i in rows]).astype(np.float32) / 255


class Reader(CalibrationDataReader):
    def __init__(self, images: np.ndarray) -> None:
        self.items = iter([{"image": image[None]} for image in images])

    def get_next(self):
        return next(self.items, None)


def classes(logits: np.ndarray) -> np.ndarray:
    return np.where(logits[:, 4] > 0, 4, logits[:, :4].argmax(axis=1))


def miou(path: Path, name: str, limit: int) -> dict:
    """Score the exported file itself, with ONNX Runtime."""
    run, data = session(path, threads=6), dataset(name)
    rows = np.arange(len(data)) if not limit else np.random.default_rng(0).permutation(len(data))[:limit]
    total = torch.zeros(4, 4, dtype=torch.long)
    for i in rows:
        image, target = data[int(i)]
        logits = run.run(None, {"image": image[None].numpy().astype(np.float32) / 255})[0]
        guess = torch.from_numpy(logits[0, :4].argmax(axis=0))
        total += confusion(guess, torch.where(target < 4, target, 255), 4)
    result = scores(total)
    return {"photos": len(rows), "miou": round(result["miou"], 4), "iou": [round(v, 4) for v in result["iou"]]}


def measure(path: Path, images: np.ndarray, reference: np.ndarray) -> dict:
    run = session(path)
    times, agree = [], []
    run.run(None, {"image": images[:1]})
    for image, expected in zip(images, reference, strict=True):
        start = time.perf_counter()
        logits = run.run(None, {"image": image[None]})[0]
        times.append((time.perf_counter() - start) * 1000)
        agree.append(float((classes(logits)[0] == expected).mean()))
    return {
        "file": path.name,
        "megabytes": round(path.stat().st_size / 1e6, 2),
        "cpu_ms_4_threads": round(float(np.median(times)), 1),
        "same_class_as_pytorch": round(float(np.mean(agree)), 5),
    }


def store_weights_in_8_bits(source: Path, target: Path) -> None:
    """Keep the calculation in float32 but store the convolution weights as int8, one scale per output channel.

    The file is almost four times smaller and nothing is calibrated. Quantising the activations to 8 bits as well
    breaks this network: a few channels need a much wider range than the rest.
    """
    model = onnx.load(str(source))
    graph = model.graph
    weights = {node.input[1] for node in graph.node if node.op_type == "Conv"}
    nodes = []
    for tensor in [t for t in graph.initializer if t.name in weights]:
        values = onnx.numpy_helper.to_array(tensor)
        scale = np.abs(values).reshape(len(values), -1).max(axis=1) / 127
        scale = np.where(scale == 0, 1, scale).astype(np.float32)
        small = np.clip(np.round(values / scale[:, None, None, None]), -127, 127).astype(np.int8)
        graph.initializer.remove(tensor)
        graph.initializer.extend(
            [
                onnx.numpy_helper.from_array(small, f"{tensor.name}_int8"),
                onnx.numpy_helper.from_array(scale, f"{tensor.name}_scale"),
                onnx.numpy_helper.from_array(np.zeros(len(values), dtype=np.int8), f"{tensor.name}_zero"),
            ]
        )
        inputs = [f"{tensor.name}_int8", f"{tensor.name}_scale", f"{tensor.name}_zero"]
        nodes.append(onnx.helper.make_node("DequantizeLinear", inputs, [tensor.name], axis=0))
    for node in reversed(nodes):
        graph.node.insert(0, node)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # PyTorch prints emoji, which Windows cannot write to a redirected output
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--untrained", help="model name, random weights")
    p.add_argument("--size", type=int, default=256, help="working size, only with --untrained")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-int8", action="store_true")
    p.add_argument("--score", choices=SETS, nargs="*", default=[], help="also compute the mIoU on these sets")
    p.add_argument("--score-limit", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    module = load(args.checkpoint) if args.checkpoint else LitSegmenter(args.untrained, args.size, pretrained=False)
    net = Exportable(module.cpu().eval()).eval()
    images = photos(12, seed=1)
    with torch.no_grad():
        expected = net(torch.from_numpy(images)).numpy()

    full = args.out / "rovia.onnx"
    torch.onnx.export(
        net,
        (torch.from_numpy(images[:1]),),
        str(full),
        input_names=["image"],
        output_names=["logits"],
        opset_version=18,
        external_data=False,
    )
    onnx.checker.check_model(str(full))
    difference = float(np.abs(session(full).run(None, {"image": images[:1]})[0] - expected[:1]).max())
    print(f"largest difference with PyTorch: {difference:.2e}")
    if difference > 1e-2:
        raise SystemExit("the exported model does not match PyTorch")

    compact = args.out / "rovia-weights8.onnx"
    store_weights_in_8_bits(full, compact)
    results = [measure(full, images, classes(expected)), measure(compact, images, classes(expected))]
    if not args.no_int8:
        prepared, small = args.out / "prepared.onnx", args.out / "rovia-int8.onnx"
        quant_pre_process(str(full), str(prepared))
        quantize_static(
            str(prepared),
            str(small),
            Reader(photos(64, seed=2)),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv"],
        )
        prepared.unlink()
        results.append(measure(small, images, classes(expected)))
    for result in results:
        for name in args.score:
            result[name] = miou(args.out / result["file"], name, args.score_limit)
        print(json.dumps(result), flush=True)
    (args.out / "export.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
