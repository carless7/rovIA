"""Copy an exported model into the web app and describe it in model.json.

Usage: python scripts/publish_model.py logs/export/rovia.onnx --version 2026-12-24
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

OUT = Path("web/public/model")
LIMIT = 25 * 1024 * 1024  # Cloudflare does not serve larger files


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--version", required=True)
    p.add_argument("--untrained", action="store_true")
    args = p.parse_args()
    size = args.model.stat().st_size
    if size > LIMIT:
        raise SystemExit(f"{size / 1e6:.1f} MB is over the 25 MiB limit per file")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.model, OUT / "rovia.onnx")
    description = {
        "version": args.version,
        "file": "rovia.onnx",
        "bytes": size,
        "input": {"name": "image", "shape": [1, 1, 512, 512], "type": "float32", "range": [0, 1]},
        "output": {"name": "logits", "shape": [1, 5, 512, 512], "type": "float32"},
        "camera": {"height_m": 2.0, "fov_deg": 45.0},
        "trained": not args.untrained,
    }
    (OUT / "model.json").write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{args.model} -> {OUT}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
