import { expect, it } from "vitest";
import { agreement, decodeLogits } from "../src/decode.ts";

/** One column per pixel: soil, bedrock, sand, big rock, out of range. */
const planes = (...pixels: number[][]): Float32Array =>
  Float32Array.from([0, 1, 2, 3, 4].flatMap((channel) => pixels.map((pixel) => pixel[channel])));

it("takes the softmax over the four terrain classes only", () => {
  const { mask, confidence } = decodeLogits(planes([0, 0, 0, 0, -9], [1, 3, 2, 0, -9], [0, 0, 5, 0, 0]), 3);
  expect([...mask]).toEqual([0, 1, 2]);
  const softmax = Math.exp(3) / (Math.exp(1) + Math.exp(3) + Math.exp(2) + 1);
  expect(confidence[0]).toBe(Math.round(255 / 4));
  expect(confidence[1]).toBe(Math.round(softmax * 255));
});

it("marks a pixel as out of range only above 0.5", () => {
  const { mask, confidence } = decodeLogits(planes([9, 0, 0, 0, 2], [9, 0, 0, 0, 0], [9, 0, 0, 0, -0.1]), 3);
  expect([...mask]).toEqual([4, 0, 0]);
  expect(confidence[0]).toBe(Math.round(255 / (1 + Math.exp(-2))));
});

it("survives very large logits", () => {
  const { mask, confidence } = decodeLogits(planes([1000, 0, 0, 999, -1000], [-1000, -1000, -1000, -900, 1000]), 2);
  expect([...mask]).toEqual([0, 4]);
  expect(confidence[0]).toBe(Math.round(255 / (1 + Math.exp(-1))));
  expect(confidence[1]).toBe(255);
});

it("rejects an output of the wrong size", () => {
  expect(() => decodeLogits(new Float32Array(9), 2)).toThrow();
});

it("measures agreement between two masks", () => {
  expect(agreement(Uint8Array.of(0, 1, 2, 4), Uint8Array.of(0, 1, 3, 4))).toBe(0.75);
  expect(() => agreement(new Uint8Array(3), new Uint8Array(4))).toThrow();
});
