/** Small helpers to build pieces of the page. */

export const $ = <T extends Element = HTMLElement>(selector: string): T => document.querySelector<T>(selector)!;

type Child = Node | string | null | undefined | false;

/** Creates an element: attributes that start with "on" are listeners, the rest are set as they are. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attributes: Record<string, string | boolean | ((event: Event) => void)> = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (typeof value === "function") node.addEventListener(name.slice(2), value);
    else if (typeof value === "boolean") node.toggleAttribute(name, value);
    else node.setAttribute(name, value);
  }
  node.append(...children.filter((child): child is Node | string => Boolean(child)));
  return node;
}

/** A photo with canvases on top, all of the same size. */
export function layers(photo: string, alt: string, ...canvases: HTMLCanvasElement[]): HTMLDivElement {
  return h("div", { class: "layers" }, h("img", { src: photo, alt, loading: "lazy", decoding: "async" }), ...canvases);
}

export function whenVisible(node: Element, run: () => void): void {
  const observer = new IntersectionObserver(
    (entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      observer.disconnect();
      run();
    },
    { rootMargin: "400px" },
  );
  observer.observe(node);
}
