"""Turn the frames saved by web/scripts/record.mjs into a GIF.

Usage: python scripts/make_gif.py <folder> docs/demo.gif [--width 800] [--fps 12]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

COLOURS = json.loads(Path("web/src/colours.json").read_text())
TERRAIN = [COLOURS[name] for name in ("soil", "bedrock", "sand", "big_rock")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--fps", type=int, default=12)
    args = p.parse_args()
    times = json.loads((args.folder / "frames.json").read_text())
    files = sorted((args.folder / "frames").glob("*.png"))[: len(times)]

    # The screen only sends a frame when something changes, so take the last one seen at each tick.
    ticks = [i / args.fps for i in range(int(times[-1] * args.fps) + 1)]
    chosen = [max(k for k, t in enumerate(times) if t <= tick) for tick in ticks]
    frames, durations = [], []
    for k, previous in zip(chosen, [None, *chosen], strict=False):
        if k == previous:
            durations[-1] += round(1000 / args.fps)
            continue
        with Image.open(files[k]) as image:
            image = image.convert("RGB")
            size = (args.width, round(image.height * args.width / image.width))
            frames.append(image.resize(size, Image.Resampling.LANCZOS))
        durations.append(round(1000 / args.fps))
    durations[-1] += 1500

    # One palette for the whole film: with a palette per frame the colours would flicker. The terrain colours get an
    # area of their own, because some of them fill very few pixels.
    samples = frames[:: max(1, len(frames) // 8)][:8]
    height = frames[0].height
    sheet = Image.new("RGB", (args.width, height * len(samples) + 4 * 40))
    for i, frame in enumerate(samples):
        sheet.paste(frame, (0, i * height))
    for i, colour in enumerate(TERRAIN):
        sheet.paste(colour, (0, height * len(samples) + 40 * i, args.width, height * len(samples) + 40 * (i + 1)))
    palette = sheet.quantize(255, method=Image.Quantize.MEDIANCUT)
    flat = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    flat[0].save(args.out, save_all=True, append_images=flat[1:], duration=durations, loop=0, optimize=True)
    print(f"{len(flat)} frames, {sum(durations) / 1000:.1f} s, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
