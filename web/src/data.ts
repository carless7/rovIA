/** Everything that comes from the training side. The formats are described in docs/contract.md. */

import { pick, type Text } from "./i18n.ts";
import { decodeGreyPng } from "./png.ts";

export interface Model {
  version: string;
  file: string;
  bytes: number;
  input: { name: string };
  output: { name: string };
  camera: { height_m: number; fov_deg: number };
  trained: boolean;
}

export interface Item {
  id: string;
  rover: string;
  source: string;
  split: "test" | "val" | "train";
  kind: "success" | "failure" | "other_rover";
  horizon: number;
  title: Text;
  note: Text;
  image: string;
  input: string;
  prediction: string;
  confidence: string;
  label?: string;
  scores?: { accuracy: number; miou: number };
  /** Small version of the photo. Not in the contract yet: we use the full image when it is missing. */
  thumb?: string;
}

export interface Gallery {
  size: number;
  items: Item[];
}

export interface Results {
  final: boolean;
  test_images: number;
  /** Mean of soil, bedrock and sand, and how much of the test is big rock. */
  without_rock: { val: number; test: number; rock_share: number };
  /** Trips on the test photos. Avoidable: the straight line crosses sand or rock, and a clean way exists. */
  routes: { trips: number; avoidable: number; solved: number; danger_straight: number; danger_route: number };
  models: {
    id: string;
    name: Text;
    val_miou: number | null;
    test_miou: number | null;
    iou: Record<"soil" | "bedrock" | "sand" | "big_rock", number> | null;
    parameters: number | null;
    selected: boolean;
  }[];
  deployment: { variant: Text; megabytes: number; test_miou: number | null; cpu_ms: number | null }[];
}

/** The arrays of one photo, all of size x size. */
export interface Layers {
  mask: Uint8Array;
  confidence: Uint8Array;
  label: Uint8Array | null;
}

/** Null when the file is missing or is not JSON, so that every part of the page can do without it. */
export async function loadJson<T>(path: string): Promise<T | null> {
  try {
    const response = await fetch(path);
    return response.ok ? ((await response.json()) as T) : null;
  } catch {
    return null;
  }
}

/** Titles are written by hand and may still be empty. */
export const titleOf = (item: Item): string => pick(item.title) || item.id;

export const galleryUrl = (path: string): string => `/gallery/${path}`;

export async function loadGrey(path: string, size: number): Promise<Uint8Array> {
  const response = await fetch(galleryUrl(path));
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  const image = await decodeGreyPng(new Uint8Array(await response.arrayBuffer()));
  if (image.width !== size || image.height !== size) throw new Error(`${path}: expected ${size} x ${size} pixels`);
  return image.data;
}

const cache = new Map<string, Promise<Layers>>();

export function loadLayers(item: Item, size: number): Promise<Layers> {
  let layers = cache.get(item.id);
  if (!layers) {
    layers = Promise.all([
      loadGrey(item.prediction, size),
      loadGrey(item.confidence, size),
      // A photo without a label is normal, and a broken one should not take the rest down.
      item.label ? loadGrey(item.label, size).catch(() => null) : null,
    ]).then(([mask, confidence, label]) => ({ mask, confidence, label }));
    layers.catch(() => cache.delete(item.id));
    cache.set(item.id, layers);
  }
  return layers;
}
