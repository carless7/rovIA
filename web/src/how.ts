/** "How good is it?": the models beside, and what the numbers mean. Every number comes from results.json. */

import type { Results } from "./data.ts";
import { $, h } from "./dom.ts";
import { type Key, number, pick, t } from "./i18n.ts";
import { CLASS_NAMES } from "./paint.ts";

type Column = { title: string; cells: (Node | string)[]; numeric?: boolean };

function table(columns: Column[]): HTMLElement {
  const rows = columns[0].cells.map((_, row) =>
    h(
      "tr",
      {},
      ...columns.map((column, i) =>
        h(i ? "td" : "th", { ...(i ? {} : { scope: "row" }), class: column.numeric ? "number" : "" }, column.cells[row]),
      ),
    ),
  );
  const head = columns.map((column) =>
    h("th", { scope: "col", class: column.numeric ? "number" : "" }, column.title),
  );
  return h(
    "div",
    { class: "scroll", tabindex: "0", role: "region", "aria-label": columns[0].title },
    h("table", {}, h("thead", {}, h("tr", {}, ...head)), h("tbody", {}, ...rows)),
  );
}

const cell = (value: number | null | undefined, digits: number): string =>
  value === null || value === undefined ? "–" : number(value, digits);

/** An overlap between 0 and 1, with a bar of that length in the colour of the class. */
function overlap(value: number | undefined, name: string): Node | string {
  if (value === undefined) return "–";
  const bar = h("i", { class: `bar ${name}` });
  bar.style.width = `${Math.round(value * 100)}%`;
  return h("span", { class: "overlap" }, number(value, 2), h("span", { class: "track" }, bar));
}

export function renderResults(results: Results | null, untrained: boolean): void {
  const [box, wide] = [$("#results-text"), $("#models")];
  wide.replaceChildren();
  if (untrained || !results) {
    box.replaceChildren(h("p", { class: "empty" }, t(untrained ? "how.notTrained" : "how.noResults")));
    return;
  }
  const { models, deployment, routes, without_rock: rockless } = results;
  const nodes: Node[] = [];
  if (models.length) {
    const names = models.map((model) =>
      model.selected ? h("span", {}, pick(model.name), h("em", {}, t("how.selected"))) : pick(model.name),
    );
    wide.append(
      h("h3", {}, t("how.models")),
      table([
        { title: t("how.model"), cells: names },
        { title: t("how.valMiou"), cells: models.map((m) => cell(m.val_miou, 3)), numeric: true },
        { title: t("how.testMiou"), cells: models.map((m) => cell(m.test_miou, 3)), numeric: true },
        ...CLASS_NAMES.map((name, i) => ({
          title: `IoU ${t(`class.${i}` as Key)}`,
          cells: models.map((m) => overlap(m.iou?.[name], name)),
        })),
        { title: t("how.parameters"), cells: models.map((m) => cell(m.parameters && m.parameters / 1e6, 1)), numeric: true },
      ]),
    );
    nodes.push(
      h("p", {}, `${t("how.modelsText")} ${t("how.testImages", { n: number(results.test_images) })}`),
      h(
        "p",
        {},
        t("how.rockText", {
          share: number(rockless.rock_share * 100, 1),
          val: number(rockless.val, 2),
          test: number(rockless.test, 2),
        }),
      ),
      h("h3", {}, t("how.routes")),
      h(
        "p",
        {},
        t("how.routesText", {
          trips: number(routes.trips),
          avoidable: number(routes.avoidable),
          solved: number(routes.solved * 100),
          straight: number(routes.danger_straight * 100),
          route: number(routes.danger_route * 100),
        }),
      ),
    );
  }
  if (deployment.length) {
    nodes.push(
      h("h3", {}, t("how.deployment")),
      h("p", { class: "deployment-text" }, t("how.deploymentText")),
      table([
        { title: t("how.variant"), cells: deployment.map((d) => pick(d.variant)) },
        { title: t("how.size"), cells: deployment.map((d) => cell(d.megabytes, 1)), numeric: true },
        { title: t("how.testMiou"), cells: deployment.map((d) => cell(d.test_miou, 3)), numeric: true },
        { title: t("how.time"), cells: deployment.map((d) => cell(d.cpu_ms, 0)), numeric: true },
      ]),
      h("p", { class: "small" }, `* ${t("how.used")}`),
    );
  }
  box.replaceChildren(...nodes);
}
