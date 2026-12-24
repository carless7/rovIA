/** "What it doubts": the chosen photo as the network sees it, its doubts, and the experts' opinion. */

import { galleryUrl, type Item, type Layers, titleOf } from "./data.ts";
import { $, h } from "./dom.ts";
import { number, t } from "./i18n.ts";
import { showLens } from "./lens.ts";
import { differenceImage, doubtImage, labelImage, terrainImage } from "./paint.ts";
import { OUT } from "./planner.ts";

const MODES = ["doubt", "differences", "network", "experts"] as const;
let mode: (typeof MODES)[number] = "doubt";

/** Mean confidence on the ground that the experts labelled, to set it against the share of right pixels. */
function meanConfidence({ mask, confidence, label }: Layers): number {
  let [sum, count] = [0, 0];
  for (let i = 0; i < mask.length; i++) {
    if (!label || label[i] >= OUT || mask[i] >= OUT) continue;
    sum += confidence[i];
    count++;
  }
  return count ? sum / count / 255 : 0;
}

export function renderDoubts(item: Item, data: Layers, size: number, opacity: number): void {
  const { label } = data;
  const modes = MODES.filter((name) => label || name === "doubt" || name === "network");
  if (!modes.includes(mode)) mode = "doubt";
  const images = {
    doubt: () => doubtImage(data.mask, data.confidence, size),
    network: () => terrainImage(data.mask, size),
    differences: () => differenceImage(data.mask, label!, size),
    experts: () => labelImage(label!, size),
  };
  const plain = mode === "network" || mode === "experts";
  showLens({
    photo: galleryUrl(item.image),
    alt: titleOf(item),
    image: images[mode](),
    opacity: plain ? opacity : 0.85,
    terrain: plain,
  });

  const swatch = (kind: string, text: string): HTMLElement => h("span", { class: "key" }, h("i", { class: kind }), text);
  const key = h("p", { class: "keys" });
  if (mode === "doubt") key.append(h("span", { class: "scale" }, t("doubts.sure"), h("i"), t("doubts.unsure")));
  if (mode === "differences") key.append(swatch("different", t("doubts.different")));
  if (mode === "differences" || mode === "experts") key.append(swatch("unlabelled", t("doubts.unlabelled")));
  if (mode === "network") key.append(t("doubts.networkText"));

  const meter = (name: string, value: number): HTMLElement => {
    const bar = h("i", { class: "bar" });
    bar.style.width = `${value * 100}%`;
    const text = `${number(Math.floor(value * 1000) / 10, 1)}${t("percent")}`;
    return h("li", {}, h("span", {}, name), h("b", {}, text), h("span", { class: "track" }, bar));
  };
  const parts: (Node | false)[] = [
    h(
      "div",
      { class: "modes", role: "group", "aria-label": t("nav.doubts") },
      ...modes.map((name) =>
        h(
          "button",
          {
            type: "button",
            "aria-pressed": String(name === mode),
            onclick: () => {
              mode = name;
              renderDoubts(item, data, size, opacity);
              $<HTMLElement>('.modes [aria-pressed="true"]').focus();
            },
          },
          t(`doubts.${name}`),
        ),
      ),
    ),
    key,
    Boolean(label && item.scores) &&
      h(
        "div",
        { class: "meters" },
        h("h3", {}, t("doubts.photo")),
        h(
          "ul",
          {},
          meter(t("doubts.right"), item.scores?.accuracy ?? 0),
          meter(t("doubts.confident"), meanConfidence(data)),
        ),
      ),
    !label && h("p", { class: "empty" }, t("doubts.noLabel")),
  ];
  $("#doubts-tools").replaceChildren(...parts.filter((part): part is Node => Boolean(part)));
}
