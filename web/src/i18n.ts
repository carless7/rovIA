import site from "./site.json";
import strings from "./strings.json";

export type Lang = "en" | "ca";
export type Key = keyof typeof strings;
export type Text = Record<Lang, string>;

let lang: Lang = "en";

export const language = (): Lang => lang;

/** The text for a key, with {name} and other marks replaced by the values given. */
export function t(key: Key, values: Record<string, string | number> = {}): string {
  const known: Record<string, string | number> = { name: site.name, ...values };
  return strings[key][lang].replace(/\{(\w+)\}/g, (_, name: string) => String(known[name] ?? ""));
}

/** A text that comes from the data files, which may be missing in one language. */
export const pick = (text?: Partial<Text>): string => text?.[lang] || text?.en || "";

export function number(value: number, digits = 0): string {
  return new Intl.NumberFormat(lang === "ca" ? "ca-ES" : "en-GB", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

/** Fills every element with data-i18n (text) or data-i18n-label (accessible name). */
export function translatePage(): void {
  document.documentElement.lang = lang;
  for (const node of document.querySelectorAll<HTMLElement>("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n as Key);
  }
  for (const node of document.querySelectorAll<HTMLElement>("[data-i18n-label]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nLabel as Key));
  }
}

/** English unless the address says ?lang=ca or the visitor chose Catalan before. */
export function startLanguage(): void {
  const asked = new URLSearchParams(location.search).get("lang");
  let saved: string | null = null;
  try {
    saved = localStorage.getItem("lang");
  } catch {
    // Storage can be turned off. English is fine.
  }
  lang = (asked ?? saved) === "ca" ? "ca" : "en";
}

export function setLanguage(next: Lang): void {
  lang = next;
  try {
    localStorage.setItem("lang", next);
  } catch {
    // See above: the choice lasts until the page is closed.
  }
  translatePage();
}
