/** "What it doubts": the chosen photo as the network sees it, its doubts, and the experts' opinion. */

import type { Item, Layers } from "./data.ts";
import { galleryUrl, titleOf } from "./data.ts";
import { $, h, layers } from "./dom.ts";
import { t } from "./i18n.ts";
import { differenceImage, doubtImage, labelImage, show, terrainImage } from "./paint.ts";

let view: "differences" | "experts" = "differences";

export function renderDoubts(item: Item, data: Layers, size: number): void {
  const photo = galleryUrl(item.image);
  const alt = titleOf(item);
  const canvas = (image: ImageData): HTMLCanvasElement => {
    const node = h("canvas");
    show(node, image);
    return node;
  };
  const swatch = (kind: string, text: string): HTMLElement => h("span", { class: "key" }, h("i", { class: kind }), text);

  const network = h(
    "figure",
    {},
    h("figcaption", {}, t("doubts.network")),
    layers(photo, alt, canvas(terrainImage(data.mask, size))),
  );
  const doubt = h(
    "figure",
    {},
    h("figcaption", {}, t("doubts.doubt")),
    layers(photo, alt, canvas(doubtImage(data.mask, data.confidence, size))),
    h("p", { class: "keys" }, h("span", { class: "scale" }, t("doubts.sure"), h("i"), t("doubts.unsure"))),
  );

  const experts = h("figure", {}, h("figcaption", {}, t("doubts.compare")));
  const { label } = data;
  if (label) {
    const picture = h("canvas");
    const keys = h("p", { class: "keys" });
    const buttons = (["differences", "experts"] as const).map((name) =>
      h("button", { type: "button", onclick: () => choose(name) }, t(`doubts.${name}`)),
    );
    const choose = (name: typeof view): void => {
      view = name;
      show(picture, name === "experts" ? labelImage(label, size) : differenceImage(data.mask, label, size));
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === (name === "experts" ? 1 : 0))));
      keys.replaceChildren(
        ...(name === "differences" ? [swatch("different", t("doubts.different"))] : []),
        swatch("unlabelled", t("doubts.unlabelled")),
      );
    };
    choose(view);
    experts.append(layers(photo, alt, picture), keys, h("div", { class: "switch" }, ...buttons));
  } else {
    experts.append(h("p", { class: "empty" }, t("doubts.noLabel")));
  }
  $("#doubts-figures").replaceChildren(network, doubt, experts);
}
