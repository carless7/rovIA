/** From the raw output of the network to classes and confidence, as docs/contract.md describes. */

import { OUT } from "./planner.ts";

export interface Prediction {
  /** One class value per pixel. */
  mask: Uint8Array;
  /** round(confidence * 255) per pixel, like confidence.png. */
  confidence: Uint8Array;
}

/** Logits are five planes of `pixels` values: four terrain classes (softmax) and out of range (sigmoid). */
export function decodeLogits(logits: Float32Array, pixels: number): Prediction {
  if (logits.length !== pixels * 5) throw new Error(`expected ${pixels * 5} logits, got ${logits.length}`);
  const mask = new Uint8Array(pixels);
  const confidence = new Uint8Array(pixels);
  for (let i = 0; i < pixels; i++) {
    const out = 1 / (1 + Math.exp(-logits[4 * pixels + i]));
    if (out > 0.5) {
      mask[i] = OUT;
      confidence[i] = Math.round(out * 255);
      continue;
    }
    let best = 0;
    for (let k = 1; k < 4; k++) if (logits[k * pixels + i] > logits[best * pixels + i]) best = k;
    // Dividing by the largest exponential keeps big logits from overflowing.
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += Math.exp(logits[k * pixels + i] - logits[best * pixels + i]);
    mask[i] = best;
    confidence[i] = Math.round(255 / sum);
  }
  return { mask, confidence };
}

/** Share of pixels, between 0 and 1, where two masks have the same class. */
export function agreement(a: Uint8Array, b: Uint8Array): number {
  if (a.length !== b.length) throw new Error("the masks have different sizes");
  let same = 0;
  for (let i = 0; i < a.length; i++) if (a[i] === b[i]) same++;
  return same / a.length;
}
