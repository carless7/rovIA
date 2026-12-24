/** "Where it fails": the photos chosen because the network gets them wrong, and those from other rovers. */

import { galleryUrl, type Item, loadLayers, titleOf } from "./data.ts";
import { $, h, layers, whenVisible } from "./dom.ts";
import { number, pick, t } from "./i18n.ts";
import { labelImage, show, terrainImage } from "./paint.ts";

function card(item: Item, size: number, scores: boolean, open: (item: Item) => void): HTMLElement {
  const network = h("canvas", { class: "one" });
  const other = h("canvas", { class: "two" });
  const left = t("fails.network");
  const right = item.label ? t("fails.experts") : t("fails.photo");
  const picture = layers(galleryUrl(item.image), titleOf(item), network, other);
  const slider = h("input", {
    type: "range",
    min: "0",
    max: "100",
    value: "50",
    "aria-label": t("fails.slider", { left, right }),
    oninput: () => picture.style.setProperty("--split", `${slider.value}%`),
  });
  picture.classList.add("compare");
  picture.append(h("span", { class: "tag" }, left), h("span", { class: "tag right" }, right), h("i"), slider);

  whenVisible(picture, () => {
    loadLayers(item, size).then(
      ({ mask, label }) => {
        show(network, terrainImage(mask, size));
        if (label) show(other, labelImage(label, size));
      },
      () => picture.replaceWith(h("p", { class: "empty" }, t("explore.noPhoto"))),
    );
  });

  const { accuracy, miou } = item.scores ?? {};
  return h(
    "article",
    {},
    picture,
    h("h4", {}, titleOf(item)),
    pick(item.note) && h("p", {}, pick(item.note)),
    scores &&
      accuracy !== undefined &&
      miou !== undefined &&
      h("p", { class: "small" }, t("fails.scores", { accuracy: number(accuracy * 100), miou: number(miou, 2) })),
    h("button", { type: "button", class: "link", onclick: () => open(item) }, t("fails.open")),
  );
}

export function renderFails(items: Item[], size: number, scores: boolean, open: (item: Item) => void): void {
  const groups = [
    ["failure", "fails.failure", null],
    ["other_rover", "fails.otherRover", "fails.otherRoverText"],
  ] as const;
  const nodes = groups.flatMap(([kind, title, text]) => {
    const some = items.filter((item) => item.kind === kind);
    if (!some.length) return [];
    const cards = some.map((item) => card(item, size, scores, open));
    return [h("h3", {}, t(title)), text && h("p", { class: "lead" }, t(text)), h("div", { class: "cards" }, ...cards)];
  });
  const filled = nodes.filter((node): node is HTMLHeadingElement => Boolean(node));
  $("#fails-list").replaceChildren(...(filled.length ? filled : [h("p", { class: "empty" }, t("fails.none"))]));
}
