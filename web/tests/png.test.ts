import { deflateSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { decodeGreyPng } from "../src/png.ts";

const chunk = (type: string, body: Uint8Array): Buffer => {
  const head = Buffer.alloc(4);
  head.writeUInt32BE(body.length);
  return Buffer.concat([head, Buffer.from(type, "latin1"), body, Buffer.alloc(4)]); // the reader skips the CRC
};

function encode(data: Uint8Array, width: number, filter: number, colour = 0): Uint8Array {
  const height = data.length / width;
  const raw = Buffer.alloc(height * (width + 1));
  const at = (row: number, col: number): number => (row < 0 || col < 0 ? 0 : data[row * width + col]);
  for (let row = 0; row < height; row++) {
    raw[row * (width + 1)] = filter;
    for (let col = 0; col < width; col++) {
      const [left, up, corner] = [at(row, col - 1), at(row - 1, col), at(row - 1, col - 1)];
      const p = left + up - corner;
      const nearest = [left, up, corner].reduce((a, b) => (Math.abs(p - b) < Math.abs(p - a) ? b : a));
      const guess = [0, left, up, Math.floor((left + up) / 2), nearest][filter];
      raw[row * (width + 1) + 1 + col] = (at(row, col) - guess) & 255;
    }
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, colour, 0, 0, 0], 8);
  const packed = deflateSync(raw);
  const signature = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
  return Buffer.concat([
    signature,
    chunk("IHDR", header),
    chunk("gAMA", Uint8Array.of(0, 0, 0xb1, 0x8f)), // a colour hint that a canvas could apply and we must ignore
    chunk("IDAT", packed.subarray(0, 20)),
    chunk("IDAT", packed.subarray(20)),
    chunk("IEND", new Uint8Array()),
  ]);
}

describe("grey PNG reader", () => {
  const width = 256;
  const every = Uint8Array.from({ length: width * 16 }, (_, i) => (i * 7 + (i >> 8) * 31) & 255);
  const classes = Uint8Array.from({ length: width * 16 }, (_, i) => [0, 1, 2, 3, 4, 255][(i * i + (i >> 5)) % 6]);

  it.each([0, 1, 2, 3, 4])("returns the exact bytes with filter %i", async (filter) => {
    for (const data of [every, classes]) {
      const image = await decodeGreyPng(encode(data, width, filter));
      expect([image.width, image.height]).toEqual([width, 16]);
      expect(Buffer.from(image.data).equals(Buffer.from(data))).toBe(true);
    }
  });

  it("refuses files whose bytes are not class values", async () => {
    await expect(decodeGreyPng(encode(every, width, 0, 3))).rejects.toThrow(/grey/);
    await expect(decodeGreyPng(new TextEncoder().encode("<!doctype html>"))).rejects.toThrow(/PNG/);
    await expect(decodeGreyPng(encode(every, width, 0).subarray(0, 120))).rejects.toThrow();
  });
});
