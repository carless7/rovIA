/** "Where it fails": the photos chosen because the network gets them wrong, and those from other rovers. */

import { galleryUrl, type Item, type Layers, titleOf } from "./data.ts";
import { $, h } from "./dom.ts";
import { number, pick, t } from "./i18n.ts";
import { showLens } from "./lens.ts";
import { labelImage, terrainImage } from "./paint.ts";

const isCase = (item: Item): boolean => item.kind !== "success";

/** The photos that this section shows: first the mistakes, then the other rovers. */
export const casesOf = (items: Item[]): Item[] => [
  ...items.filter((item) => item.kind === "failure"),
  ...items.filter((item) => item.kind === "other_rover"),
];

export function renderFail(
  item: Item | null,
  data: Layers | null,
  size: number,
  opacity: number,
  scores: boolean,
  open: () => void,
): void {
  if (!item || !data || !isCase(item)) return $("#fails-case").replaceChildren(h("p", { class: "empty" }, t("fails.none")));
  const { label } = data;
  showLens({
    photo: galleryUrl(item.image),
    alt: titleOf(item),
    image: terrainImage(data.mask, size),
    opacity,
    terrain: true,
    other: label
      ? { image: labelImage(label, size), left: t("fails.network"), right: t("fails.experts") }
      : undefined,
  });
  const { accuracy, miou } = item.scores ?? {};
  const known = scores && accuracy !== undefined && miou !== undefined;
  $("#fails-case").replaceChildren(
    h("p", { class: "small" }, t(item.kind === "failure" ? "fails.failure" : "fails.otherRover")),
    h("h3", {}, titleOf(item)),
    h("p", {}, pick(item.note)),
    known
      ? h("p", { class: "small" }, t("fails.scores", { accuracy: number(accuracy * 100), miou: number(miou, 2) }))
      : "",
    h("button", { type: "button", class: "link", onclick: open }, t("fails.open")),
  );
}
