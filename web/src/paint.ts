/** Turns arrays into pictures. */

import colours from "./colours.json";
import { BIG_ROCK, GRID, OUT } from "./planner.ts";

/** Class names in the order of their values. They are also the names of the CSS classes and variables. */
export const CLASS_NAMES = ["soil", "bedrock", "sand", "big_rock"] as const;

/** A pixel as one number, in the order that ImageData keeps in memory (alpha, blue, green, red). */
const pack = (r: number, g: number, b: number, alpha: number): number =>
  ((alpha << 24) | (b << 16) | (g << 8) | r) >>> 0;

function packHex(hex: string, brightness = 1): number {
  const value = Number.parseInt(hex.slice(1), 16);
  return pack((value >> 16) * brightness, ((value >> 8) & 255) * brightness, (value & 255) * brightness, 255);
}

export const CLASS_PIXELS = CLASS_NAMES.map((name) => packHex(colours[name]));
const EDGE_PIXELS = CLASS_NAMES.map((name) => packHex(colours[name], 0.45));
const NIGHT = [12, 14, 17] as const;
const DIMMED = pack(...NIGHT, 150);
const UNLABELLED = [pack(...NIGHT, 215), pack(...NIGHT, 165)];
const WHITE = pack(255, 255, 255, 235);

/** Makes the colours of colours.json available to style.css as --soil, --bedrock... */
export function shareColours(): void {
  for (const name of CLASS_NAMES) document.documentElement.style.setProperty(`--${name}`, colours[name]);
}

function paint(size: number, pixel: (i: number, row: number, col: number) => number): ImageData {
  const image = new ImageData(size, size);
  const pixels = new Uint32Array(image.data.buffer);
  for (let row = 0, i = 0; row < size; row++) {
    for (let col = 0; col < size; col++, i++) pixels[i] = pixel(i, row, col);
  }
  return image;
}

/** Diagonal stripes, eight pixels apart. */
const stripe = (row: number, col: number, width: number): boolean => (row + col) % 8 < width;

/** Terrain classes, with a line where two of them meet and stripes on the margin the planner keeps around rocks. */
export function terrainImage(mask: Uint8Array, size: number, cost?: Float64Array): ImageData {
  const step = size / GRID;
  return paint(size, (i, row, col) => {
    const value = mask[i];
    if (value >= OUT) return DIMMED;
    if ((col + 1 < size && mask[i + 1] !== value) || (row + 1 < size && mask[i + size] !== value)) {
      return EDGE_PIXELS[value];
    }
    if (cost && value !== BIG_ROCK && stripe(row, col, 3)) {
      const cell = Math.floor(row / step) * GRID + Math.floor(col / step);
      if (cost[cell] === Infinity) return CLASS_PIXELS[BIG_ROCK];
    }
    return CLASS_PIXELS[value];
  });
}

/** Doubt as a white fog: the less sure, the thicker. Colours are only for terrain. */
export function doubtImage(mask: Uint8Array, confidence: Uint8Array, size: number): ImageData {
  const [r, g, b] = NIGHT;
  const fog = Array.from({ length: 256 }, (_, byte) => {
    // Four classes: 0.25 is as unsure as it can be.
    const doubt = Math.min(1, (1 - byte / 255) / 0.75);
    return pack(r + (255 - r) * doubt, g + (255 - g) * doubt, b + (255 - b) * doubt, 130 + 110 * doubt);
  });
  return paint(size, (i) => (mask[i] >= OUT ? DIMMED : fog[confidence[i]]));
}

/** White where the network and the experts differ. Pixels without a label are dimmed. */
export function differenceImage(mask: Uint8Array, label: Uint8Array, size: number): ImageData {
  return paint(size, (i, row, col) => {
    if (label[i] >= OUT) return UNLABELLED[stripe(row, col, 2) ? 0 : 1];
    return label[i] === mask[i] ? 0 : WHITE;
  });
}

/** The experts' label. Pixels without a label are dimmed. */
export function labelImage(label: Uint8Array, size: number): ImageData {
  return paint(size, (i, row, col) =>
    label[i] >= OUT ? UNLABELLED[stripe(row, col, 2) ? 0 : 1] : CLASS_PIXELS[label[i]],
  );
}

/** What the planner sees: light is cheap, dark is expensive, black is forbidden. */
export function costImage(cost: Float64Array): ImageData {
  let highest = 0;
  for (const value of cost) if (value !== Infinity) highest = Math.max(highest, value);
  return paint(GRID, (i) => {
    const level = cost[i] === Infinity ? 0 : 240 - 175 * Math.sqrt((cost[i] - 1) / Math.max(highest - 1, 1));
    return pack(level, level, level, 255);
  });
}

export function show(canvas: HTMLCanvasElement, image: ImageData): void {
  if (canvas.width !== image.width) canvas.width = image.width;
  if (canvas.height !== image.height) canvas.height = image.height;
  canvas.getContext("2d")!.putImageData(image, 0, 0);
}
