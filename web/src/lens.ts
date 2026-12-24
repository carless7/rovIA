/** The large photo of every section but the first: one picture on top of it, or two with a line to drag between them. */

import { $, h } from "./dom.ts";
import { fit } from "./draw.ts";
import { t } from "./i18n.ts";
import { show } from "./paint.ts";

export interface View {
  photo: string;
  alt: string;
  /** Null shows the photo alone. */
  image: ImageData | null;
  /** How much of the photo the picture hides, between 0 and 1. */
  opacity: number;
  /** Whether it shows the colours of the terrain, which need their legend. */
  terrain: boolean;
  /** A second picture on the right of the line, with the names of both. */
  other?: { image: ImageData; left: string; right: string };
  /** Lines on top, in CSS pixels. */
  lines?: (ctx: CanvasRenderingContext2D, width: number) => void;
}

const root = $("#lens");
const [photo, one, two, lines] = [
  h("img", { alt: "" }),
  h("canvas", { class: "one" }),
  h("canvas", { class: "two" }),
  h("canvas", { class: "lines" }),
];
const [left, right] = [h("span", { class: "tag" }), h("span", { class: "tag right" })];
const slider = h("input", {
  type: "range",
  min: "0",
  max: "100",
  value: "50",
  oninput: () => root.style.setProperty("--split", `${slider.value}%`),
});
root.append(photo, one, two, lines, left, right, h("i"), slider);

let view: View | null = null;

export function showLens(next: View): void {
  if (!photo.src.endsWith(next.photo)) {
    photo.src = next.photo;
    slider.value = "50";
    root.style.setProperty("--split", "50%");
  }
  view = next;
  photo.alt = next.alt;
  $("main").classList.toggle("colourless", !next.terrain);
  root.classList.toggle("compare", Boolean(next.other));
  one.hidden = !next.image;
  if (next.image) show(one, next.image);
  one.style.opacity = two.style.opacity = String(next.opacity);
  // The cost has one value per cell. Its squares should stay sharp.
  one.classList.toggle("cells", (next.image?.width ?? 512) < 256);
  if (next.other) {
    show(two, next.other.image);
    left.textContent = next.other.left;
    right.textContent = next.other.right;
    slider.setAttribute("aria-label", t("fails.slider", { left: next.other.left, right: next.other.right }));
  }
  draw();
}

function draw(): void {
  if (!root.clientWidth) return;
  const { ctx, width } = fit(lines);
  view?.lines?.(ctx, width);
}
new ResizeObserver(draw).observe(root);
