/**
 * Exact reader for 8-bit grey PNG files.
 *
 * Masks store class numbers as grey levels, so one wrong level is a wrong class. Drawing on a canvas and reading it
 * back is not exact in every browser (colour management, or noise added against fingerprinting), so we decode the
 * bytes ourselves.
 */

export interface GreyImage {
  width: number;
  height: number;
  data: Uint8Array;
}

const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

export async function decodeGreyPng(file: Uint8Array): Promise<GreyImage> {
  if (SIGNATURE.some((byte, i) => file[i] !== byte)) throw new Error("not a PNG file");
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  let width = 0;
  let height = 0;
  const parts: Uint8Array<ArrayBuffer>[] = [];
  for (let at = 8; at + 8 <= file.length; ) {
    const length = view.getUint32(at);
    const type = String.fromCharCode(...file.subarray(at + 4, at + 8));
    const body = at + 8;
    if (type === "IHDR") {
      width = view.getUint32(body);
      height = view.getUint32(body + 4);
      const [depth, colour, , , interlace] = file.subarray(body + 8, body + 13);
      if (depth !== 8 || colour !== 0 || interlace !== 0) {
        throw new Error(`expected a plain 8-bit grey PNG, got depth ${depth}, colour type ${colour}`);
      }
    } else if (type === "IDAT") {
      parts.push(new Uint8Array(file.subarray(body, body + length)));
    } else if (type === "IEND") {
      break;
    }
    at = body + length + 4;
  }

  const inflated = new Blob(parts).stream().pipeThrough(new DecompressionStream("deflate"));
  const raw = new Uint8Array(await new Response(inflated).arrayBuffer());
  if (!width || raw.length !== height * (width + 1)) throw new Error("damaged PNG file");
  return { width, height, data: unfilter(raw, width, height) };
}

/** Each row starts with the filter that was applied to it. */
function unfilter(raw: Uint8Array, width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    const filter = raw[row * (width + 1)];
    const from = row * (width + 1) + 1;
    const to = row * width;
    for (let col = 0; col < width; col++) {
      const left = col ? out[to + col - 1] : 0;
      const up = row ? out[to + col - width] : 0;
      const corner = row && col ? out[to + col - width - 1] : 0;
      let guess = 0;
      if (filter === 1) guess = left;
      else if (filter === 2) guess = up;
      else if (filter === 3) guess = (left + up) >> 1;
      else if (filter === 4) guess = paeth(left, up, corner);
      else if (filter !== 0) throw new Error(`unknown PNG filter ${filter}`);
      out[to + col] = raw[from + col] + guess;
    }
  }
  return out;
}

function paeth(left: number, up: number, corner: number): number {
  const p = left + up - corner;
  const a = Math.abs(p - left);
  const b = Math.abs(p - up);
  const c = Math.abs(p - corner);
  return a <= b && a <= c ? left : b <= c ? up : corner;
}
