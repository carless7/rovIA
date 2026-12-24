"""Gather the numbers that the web app shows, from the files in results/, into web/public/results.json.

Usage: python scripts/web_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS, OUT = Path("results"), Path("web/public/results.json")
KEYS = ("soil", "bedrock", "sand", "big_rock")
NAMES = {
    "scratch": ("U-Net of our own", "U-Net pròpia"),
    "mobilenet_v3_large": ("U-Net with MobileNetV3", "U-Net amb MobileNetV3"),
    "resnet18": ("U-Net with ResNet-18", "U-Net amb ResNet-18"),
    "segformer_b0": ("SegFormer-B0", "SegFormer-B0"),
}
VARIANTS = {
    "rovia.onnx": ("32 bits", "32 bits"),
    "rovia-weights8.onnx": ("weights in 8 bits (used here)", "pesos en 8 bits (el que fem servir)"),
    "rovia-int8.onnx": ("everything in 8 bits", "tot en 8 bits"),
}


def read(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def rounded(value: float) -> float:
    """Three decimals, rounded as in the figures and the README."""
    return float(f"{value:.3f}")


def text(pair: tuple[str, str]) -> dict:
    return {"en": pair[0], "ca": pair[1]}


def name_of(config: dict) -> dict:
    english, catalan = NAMES[config["model"]]
    details = [(f"{config['size']} px", f"{config['size']} px")]
    if config["model"] != "scratch" and config["no_pretrained"]:
        details.append(("from scratch", "des de zero"))
    if config["freeze"]:
        details.append(("frozen encoder", "encoder congelat"))
    if config["loss"] != "ce":
        details.append(
            (f"{config['loss']} loss", {"dice": "pèrdua Dice", "weighted": "pèrdua ponderada"}[config["loss"]])
        )
    if config["rock_boost"]:
        details.append(("tuned settings", "paràmetres ajustats"))
    if config["seed"]:
        details.append((f"seed {config['seed']}", f"llavor {config['seed']}"))
    return text(tuple(", ".join([base, *(d[k] for d in details)]) for k, base in enumerate((english, catalan))))


def main() -> None:
    test, validation = read("test.json"), {r["name"]: r for r in read("validation.json")}
    simple = read("baselines.json")
    models = []
    for key, name in (
        ("majority", ("Always the most common class", "Sempre la classe més comuna")),
        ("random_forest", ("Random forest", "Bosc aleatori (random forest)")),
    ):
        score = simple[key]["msl_min1"]
        models.append(
            {
                "id": key,
                "name": text(name),
                "val_miou": rounded(simple[key]["val"]["miou"]),
                "test_miou": rounded(score["miou"]),
                "iou": {k: round(v or 0, 4) for k, v in zip(KEYS, score["iou"], strict=True)},
                "parameters": None,
                "selected": False,
            }
        )
    for run in sorted(test["runs"], key=lambda r: validation[r]["miou"]):
        config = read(f"experiments/{run}.json")["config"]
        if config["seed"] or config["extra_overlap"]:
            continue  # repetitions and the leak experiment answer other questions, and are explained in the README
        score = test["runs"][run]["msl_min1"]["uncertainty"]
        models.append(
            {
                "id": run,
                "name": name_of(config),
                "val_miou": rounded(validation[run]["miou"]),
                "test_miou": rounded(score["miou"]),
                "iou": {k: score[k] for k in KEYS},
                "parameters": validation[run]["parameters"],
                "selected": run == test["selected"],
            }
        )
    deployment = [
        {
            "variant": text(VARIANTS[v["file"]]),
            "megabytes": v["megabytes"],
            "test_miou": rounded(v["msl_min1"]["miou"]),
            "cpu_ms": v["cpu_ms_4_threads"],
        }
        for v in read("export.json")
    ]
    score = test["runs"][test["selected"]]["msl_min1"]
    trips = read("routes.json")["sets"]["msl_min1"]
    result = {
        "final": True,
        "test_images": score["photos"],
        "without_rock": {
            "val": validation[test["selected"]]["miou_3"],
            "test": score["uncertainty"]["miou_3"],
            "rock_share": round(score["pixels"][3] / sum(score["pixels"]), 4),
        },
        "routes": {
            "trips": trips["requested"],
            "avoidable": trips["avoidable"],
            "solved": trips["avoidable_solved"],
            "danger_straight": trips["danger_share_straight"],
            "danger_route": trips["danger_share_route"],
        },
        "models": models,
        "deployment": deployment,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(models)} models, {len(deployment)} formats -> {OUT}")


if __name__ == "__main__":
    main()
