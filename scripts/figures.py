"""Draw the figures of the README and the presentation from the files in results/.

Usage: python scripts/figures.py [name ...]

Every figure is one function, written to docs/figures/<name>.png. A figure whose results do not exist yet is skipped.
Intervals are 95 %, from a bootstrap over rover stops.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from PIL import Image  # noqa: E402

RESULTS, OUT = Path("results"), Path("docs/figures")
INK, SOFT, GRID, SURFACE = "#191919", "#666666", "#E4E4E4", "#FFFFFF"
ACCENT, SECOND, THIRD, MUTED = "#257DE0", "#F47230", "#00B894", "#9A9A9A"
CLASSES = ("soil", "bedrock", "sand", "big rock")
KEYS = ("soil", "bedrock", "sand", "big_rock")
TERRAIN = ("#00A888", "#3D6FE0", "#E9A100", "#A3195B")  # the same as in the web app
SETS = {
    "val": "Validation: Curiosity, volunteers",
    "msl_min1": "Test: Curiosity, experts",
    "mer_min1": "Test: Spirit and Opportunity, experts",
}

plt.rcParams.update(
    {
        "font.family": "Segoe UI" if "Segoe UI" in font_manager.get_font_names() else "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "axes.edgecolor": GRID,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.titleweight": "semibold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 160,
    }
)


def read(path: str | Path) -> dict | list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def selected() -> str:
    return read(RESULTS / "selection.json")["selected"]


def heading(fig: plt.Figure, title: str, subtitle: str) -> None:
    """Title and subtitle at a fixed distance from the top edge, whatever the height."""
    height = fig.get_figheight()
    fig.text(0.015, 1 - 0.14 / height, title, fontsize=14, fontweight="semibold", va="top")
    fig.text(0.015, 1 - 0.46 / height, subtitle, fontsize=10.5, color=SOFT, va="top")


def dots(ax: plt.Axes, y: np.ndarray, values: list, intervals: list, colour: str, label: str | None = None) -> None:
    for position, value, interval in zip(y, values, intervals, strict=True):
        if interval:
            ax.plot(interval, [position] * 2, color=colour, lw=2, alpha=0.45, solid_capstyle="round")
        ax.plot(value, position, "o", ms=9, color=colour, mec=SURFACE, mew=1.5, label=label)
        label = None


def config_of(row: dict) -> dict:
    return read(RESULTS / "experiments" / f"{row['name']}.json")["config"]


def label_of(row: dict) -> str:
    names = {
        "scratch": "Own encoder",
        "mobilenet_v3_large": "MobileNetV3",
        "resnet18": "ResNet-18",
        "segformer_b0": "SegFormer-B0",
    }
    config = config_of(row)
    details = [f"{config['size']} px"]
    if config["model"] == "scratch" or config["no_pretrained"]:
        details.append("from scratch")
    elif config["freeze"]:
        details.append("frozen")
    if config["loss"] != "ce":
        details.append(f"{config['loss']} loss")
    if config["rock_boost"]:
        details.append("tuned")
    return f"{names[config['model']]}, {', '.join(details)}"


def class_share() -> plt.Figure:
    """How much of the labelled ground belongs to each class."""
    table = pd.read_csv("splits/msl_ncam.csv")
    columns = [c for c in KEYS if c in table]
    sets = {"Training": table[table.split == "train"][columns].sum().to_numpy(float)}
    if (RESULTS / "test.json").exists():
        runs = read(RESULTS / "test.json")
        run = runs["runs"][runs["selected"]]
        sets["Test, Curiosity"] = np.array(run["msl_min1"]["pixels"], float)
        sets["Test, Spirit and Opportunity"] = np.array(run["mer_min1"]["pixels"], float)
    width = 3.4 * len(sets) + 1
    fig, axes = plt.subplots(1, len(sets), figsize=(width, 3.1), sharey=True, sharex=True, squeeze=False)
    for ax, (name, counts) in zip(axes[0], sets.items(), strict=True):
        share = counts / counts.sum() * 100
        ax.barh(range(4), share, height=0.5, color=TERRAIN)
        for k, value in enumerate(share):
            ax.text(value + 1.5, k, f"{value:.1f}%" if value >= 0.1 else f"{value:.2f}%", va="center")
        ax.set_title(name)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0][0].invert_yaxis()
    heading(fig, "Big rocks are almost absent from the labels", "Share of the labelled terrain pixels")
    fig.subplots_adjust(left=0.9 / width, right=0.99, top=0.68, bottom=0.04, wspace=0.08)
    return fig


def curves() -> plt.Figure:
    """Validation mIoU after every epoch: what the pretrained encoder brings."""
    lines = {
        "e2_mobilenet_finetuned": ("ImageNet weights, fine-tuned", ACCENT),
        "e2_mobilenet_frozen": ("ImageNet weights, frozen", SECOND),
        "e2_mobilenet_random": ("Random weights", THIRD),
    }
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, (label, colour) in lines.items():
        with open(f"logs/runs/{name}/metrics.csv", encoding="utf-8") as file:
            rows = [r for r in csv.DictReader(file) if r["val_miou"]]
        # The run ends with one more validation of the best checkpoint, which is not another epoch.
        values = {int(r["epoch"]): float(r["val_miou"]) for r in rows if int(r["epoch"]) < 12}
        epochs = [e + 1 for e in sorted(values)]
        ax.plot(epochs, [values[e - 1] for e in epochs], color=colour, lw=2, solid_capstyle="round")
        ax.plot(epochs[-1], values[epochs[-1] - 1], "o", ms=8, color=colour, mec=SURFACE, mew=1.5)
        ax.text(epochs[-1] + 0.25, values[epochs[-1] - 1], f"{label}\n{values[epochs[-1] - 1]:.2f}", va="center")
    ax.set_xlim(1, 16.6)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Epoch", loc="left")
    ax.grid(axis="y")
    ax.set_ylim(0.45, 0.85)
    heading(
        fig,
        "Photos of the Earth help to read Mars",
        "mIoU on validation. Same network (MobileNetV3 U-Net) with three ways to start",
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.12)
    return fig


def models() -> plt.Figure:
    """Every model on validation, with intervals."""
    rows = []
    for row in sorted(read(RESULTS / "validation.json"), key=lambda r: r["miou"]):
        config = config_of(row)
        if config["fraction"] == 1 and not config["extra_overlap"] and not config["seed"]:
            rows.append(row)
    baseline = read(RESULTS / "baselines.json")
    simple = [
        ("Always the most common class", baseline["majority"]["val"]["miou"]),
        ("Random forest", baseline["random_forest"]["val"]["miou"]),
    ]
    chosen = selected()
    total = len(simple) + len(rows)
    fig, ax = plt.subplots(figsize=(9, 0.38 * total + 1.5))
    dots(ax, np.arange(len(simple)), [v for _, v in simple], [None] * len(simple), MUTED)
    for k, row in enumerate(rows, len(simple)):
        dots(ax, [k], [row["miou"]], [row["miou_95"]], ACCENT if row["name"] == chosen else MUTED)
    for k, value in enumerate([v for _, v in simple] + [r["miou"] for r in rows]):
        ax.text(1.0, k, f"{value:.3f}", va="center", ha="right")
    ax.set_yticks(range(total), [n for n, _ in simple] + [label_of(r) for r in rows])
    for text, row in zip(ax.get_yticklabels()[len(simple) :], rows, strict=True):
        if row["name"] == chosen:
            text.set_fontweight("semibold")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.grid(axis="x")
    heading(
        fig, "The best networks are practically tied", "mIoU on validation with 95% intervals. In blue, the chosen one"
    )
    fig.subplots_adjust(left=0.33, right=0.98, top=1 - 0.8 / fig.get_figheight(), bottom=0.35 / fig.get_figheight())
    return fig


def data_size() -> plt.Figure:
    """The same network with part of the training photos."""
    rows = {r["name"]: r for r in read(RESULTS / "validation.json")}
    points = [rows[n] for n in ("e10_mobilenet_10pct", "e10_mobilenet_30pct", "e3_mobilenet_dice") if n in rows]
    if len(points) < 3:
        raise FileNotFoundError(2, "not trained yet", "e10_mobilenet_*")
    x = [read(RESULTS / "experiments" / f"{r['name']}.json")["train_photos"] for r in points]
    y = [r["miou"] for r in points]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for photos, row in zip(x, points, strict=True):
        ax.plot([photos] * 2, row["miou_95"], color=ACCENT, lw=2, alpha=0.45, solid_capstyle="round")
    ax.plot(x, y, color=ACCENT, lw=2, marker="o", ms=9, mec=SURFACE, mew=1.5)
    for photos, value in zip(x, y, strict=True):
        ax.annotate(f"{value:.3f}", (photos, value), xytext=(9, -14), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:,}" for v in x])
    ax.minorticks_off()
    ax.set_xlim(x[0] * 0.85, x[-1] * 1.35)
    ax.set_xlabel("Training photos", loc="left")
    ax.grid(axis="y")
    heading(
        fig,
        "Three times more photos, 0.04 more mIoU",
        "mIoU on validation with 95% intervals. MobileNetV3, 256 px, 12 epochs",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.14)
    return fig


def by_class() -> plt.Figure:
    """IoU of every class for the chosen model, on validation and on the expert sets."""
    test = read(RESULTS / "test.json")
    chosen = test["selected"]
    validation = next(r for r in read(RESULTS / "validation.json") if r["name"] == chosen)
    results = {"val": validation, **{s: test["runs"][chosen][s]["uncertainty"] for s in ("msl_min1", "mer_min1")}}
    fig, ax = plt.subplots(figsize=(9, 4.3))
    for k, ((name, result), colour) in enumerate(zip(results.items(), (ACCENT, SECOND, THIRD), strict=True)):
        y = np.arange(4) + (k - 1) * 0.22
        dots(ax, y, [result[c] for c in KEYS], [result[f"{c}_95"] for c in KEYS], colour, SETS[name])
        for position, c in zip(y, KEYS, strict=True):
            ax.text(1.06, position, f"{result[c]:.2f}", va="center", ha="right", fontsize=10)
    ax.set_yticks(range(4), CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.06)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.grid(axis="x")
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 1 - 0.68 / 4.3), ncol=3, frameon=False, handletextpad=0.2)
    heading(fig, "Big rocks are the weak point everywhere", "IoU of each class with 95% intervals")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.74, bottom=0.08)
    return fig


def doubt() -> plt.Figure:
    """What is left if a person reviews everything the network doubts about."""
    test = read(RESULTS / "test.json")
    run = test["runs"][test["selected"]]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, colour in (("msl_min1", SECOND), ("mer_min1", THIRD)):
        points = [p for p in run[name]["reliability"]["coverage"] if p["accuracy"] is not None]
        x = [100 * (1 - p["coverage"]) for p in points]
        y = [100 * (1 - p["accuracy"]) for p in points]
        ax.plot(x, y, color=colour, lw=2, solid_capstyle="round", label=SETS[name])
        ax.plot(x[0], y[0], "o", ms=8, color=colour, mec=SURFACE, mew=1.5)
        ax.text(x[0] + 0.8, y[0], f"{y[0]:.1f}% wrong with no review", va="bottom")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Pixels sent to a person, least confident first (%)", loc="left")
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=False)
    heading(fig, "When the network doubts, it is wrong more often", "Wrong pixels among those not reviewed (%)")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.12)
    return fig


def routes() -> plt.Figure:
    """How much of the way crosses sand or big rock, on the trips where a clean way exists."""
    sets = read(RESULTS / "routes.json")["sets"]
    shown = [name for name in SETS if sets[name]["avoidable"]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for k, (key, label, colour) in enumerate(
        (("danger_share_straight", "Straight line", MUTED), ("danger_share_route", "Planned route", ACCENT))
    ):
        y = np.arange(len(shown)) + (k - 0.5) * 0.34
        values = [100 * sets[name][key] for name in shown]
        ax.barh(y, values, height=0.3, color=colour, label=label)
        for position, value in zip(y, values, strict=True):
            ax.text(value + 0.6, position, f"{value:.0f}%" if value >= 10 else f"{value:.1f}%", va="center")
    ax.set_xlim(0, 60)
    for k, name in enumerate(shown):
        r = sets[name]
        low, high = (100 * v for v in r["avoidable_solved_95"])
        solved = f"{100 * r['avoidable_solved']:.0f}% of the routes are clean"
        text = f"{solved}\n[{low:.0f}, {high:.0f}], {r['avoidable']} trips"
        ax.text(60, k, text, va="center", ha="right", color=SOFT, fontsize=10)
    ax.set_yticks(range(len(shown)), [SETS[s].replace(": ", ":\n") for s in shown])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 1 - 0.66 / 3.6), ncol=2, frameon=False)
    heading(
        fig,
        "The routes cut the danger by more than half",
        "Part of the way over sand or big rock, on trips where a clean way exists according to the labels",
    )
    fig.subplots_adjust(left=0.27, right=0.98, top=0.7, bottom=0.03)
    return fig


def paint(image: np.ndarray, classes: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Colour the terrain over the photo. Anything that is not terrain is dimmed."""
    base = np.repeat(image[..., None] / 255, 3, axis=2)
    result = base * 0.35
    for k, colour in enumerate(TERRAIN):
        result[classes == k] = (1 - strength) * base[classes == k] + strength * np.array(to_rgb(colour))
    return result


def examples() -> plt.Figure:
    """Photo, prediction and expert label for the photos in the web gallery."""
    folder = Path("web/public/gallery")
    items = {i["id"]: i for i in read(folder / "gallery.json")["items"]}
    wanted = [i["id"] for i in read("web/gallery-items.json") if i.get("figure")]
    fig, axes = plt.subplots(3, len(wanted), figsize=(2.6 * len(wanted) + 0.6, 8.6))
    for column, key in enumerate(wanted):
        item = items[key]
        photo = np.asarray(Image.open(folder / item["image"]).convert("L").resize((512, 512)))
        planes = [np.asarray(Image.open(folder / item[n])) for n in ("prediction", "label")]
        shown = [np.repeat(photo[..., None] / 255, 3, axis=2), *(paint(photo, p) for p in planes)]
        for ax, picture in zip(axes[:, column], shown, strict=True):
            ax.imshow(picture, interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines["bottom"].set_visible(False)
        axes[0, column].set_title(f"{item['rover']}\n{100 * item['scores']['accuracy']:.0f}% right", fontsize=11)
    for ax, name in zip(axes[:, 0], ("Photo", "Network", "Experts"), strict=True):
        ax.set_ylabel(name, color=INK, fontsize=11)
    marks = [
        plt.Line2D([], [], marker="s", ls="", ms=9, color=c, label=n) for c, n in zip(TERRAIN, CLASSES, strict=True)
    ]
    fig.legend(handles=marks, loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.03, 0))
    fig.subplots_adjust(left=0.05, right=0.995, top=0.94, bottom=0.05, wspace=0.03, hspace=0.03)
    return fig


FIGURES = (class_share, curves, models, data_size, by_class, doubt, routes, examples)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:]
    for draw in FIGURES:
        if wanted and draw.__name__ not in wanted:
            continue
        try:
            figure = draw()
        except FileNotFoundError as error:
            print(f"skipped {draw.__name__}: {error.filename} is missing")
            continue
        figure.savefig(OUT / f"{draw.__name__}.png")
        plt.close(figure)
        print("drew", draw.__name__)


if __name__ == "__main__":
    main()
