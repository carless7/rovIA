import { expect, test } from "vitest";
import type { Point } from "../src/draw.ts";
import { along, groundPath, headingAt, rockFeet } from "../src/drive.ts";
import { BIG_ROCK, type Camera, ground } from "../src/planner.ts";
import { rowAtDepth } from "../src/draw.ts";

const camera: Camera = { size: 512, horizon: 100, heightM: 2, fovDeg: 45 };
const pixel = (x: number, z: number): Point => {
  const row = rowAtDepth(camera, z);
  return [camera.size / 2 + (x * (row - camera.horizon)) / camera.heightM, row];
};

test("a path is measured in metres on the ground, not in pixels", () => {
  const path = groundPath(camera, [pixel(0, 4), pixel(0, 7), pixel(2, 7)]);
  expect(path.total).toBeCloseTo(5, 6);
  expect(along(path, 1.5)[1]).toBeCloseTo(5.5, 6);
  expect(along(path, 4)[0]).toBeCloseTo(1, 6);
  expect(along(path, -3)).toEqual(along(path, 0));
  expect(along(path, 99)[0]).toBeCloseTo(2, 6);
});

test("the rover looks where it goes", () => {
  const path = groundPath(camera, [pixel(0, 4), pixel(0, 7), pixel(2, 7)]);
  expect(headingAt(path, 1)).toBeCloseTo(0, 6);
  expect(headingAt(path, 4)).toBeCloseTo(Math.PI / 2, 6);
  expect(headingAt(path, 3)).toBeGreaterThan(0.3);
});

test("the camera of the drawing is the camera of the planner", () => {
  const [x, y] = pixel(1.5, 9);
  const [gx, gz] = ground(camera, y, x);
  expect(gx).toBeCloseTo(1.5, 6);
  expect(gz).toBeCloseTo(9, 6);
});

test("every pixel of a rock knows where that rock meets the ground", () => {
  const size = 8;
  const mask = new Uint8Array(size * size);
  for (const row of [2, 3, 4, 7]) mask[row * size + 5] = BIG_ROCK;
  const feet = rockFeet(mask, size);
  expect([2, 3, 4, 7].map((row) => feet[row * size + 5])).toEqual([4, 4, 4, 7]);
  expect(feet[5 * size + 5]).toBe(0);
  expect(feet[3 * size + 4]).toBe(0);
});
