/** Runs the network away from the page, so that nothing freezes meanwhile. */

import type * as Ort from "onnxruntime-web";
import jspiJs from "onnxruntime-web/ort-wasm-simd-threaded.jspi.mjs?url";
import jspiWasm from "onnxruntime-web/ort-wasm-simd-threaded.jspi.wasm?url";
import wasmJs from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import wasmWasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import type { Model } from "./data.ts";
import { decodeLogits } from "./decode.ts";

export type Backend = { name: "webgpu" } | { name: "wasm"; threads: number };
export type Request = { model: Model; url: string; input: Uint8Array };
export type Reply =
  | { type: "download"; share: number }
  | { type: "starting" | "running" }
  | { type: "done"; mask: Uint8Array; confidence: Uint8Array; ms: number; backend: Backend }
  | { type: "error"; message: string };

interface Runner {
  ort: typeof Ort;
  session: Ort.InferenceSession;
  backend: Backend;
}

const tell = (reply: Reply, transfer: Transferable[] = []): void => self.postMessage(reply, { transfer });
let runner: Promise<Runner> | null = null;

async function download(url: string, bytes: number): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`model: ${response.status}`);
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let loaded = 0;
  for await (const part of response.body as unknown as AsyncIterable<Uint8Array<ArrayBuffer>>) {
    parts.push(part);
    loaded += part.length;
    tell({ type: "download", share: Math.min(1, loaded / bytes) });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

/**
 * The usual WebGPU build of the runtime is larger than the 25 MiB that the host accepts per file. The JSPI build
 * fits, so WebGPU is used only in browsers with JSPI. The rest use the smaller WebAssembly build.
 */
async function hasWebGpu(): Promise<boolean> {
  if (!("Suspending" in WebAssembly) || !("gpu" in navigator)) return false;
  const gpu = navigator.gpu as { requestAdapter(): Promise<unknown> };
  return Boolean(await gpu.requestAdapter().catch(() => null));
}

async function start(model: Model, url: string, input: Uint8Array): Promise<Runner> {
  const [data, webgpu] = await Promise.all([download(url, model.bytes), hasWebGpu()]);
  tell({ type: "starting" });
  if (webgpu) {
    try {
      const ort = (await import("onnxruntime-web/jspi")) as unknown as typeof Ort;
      ort.env.wasm.wasmPaths = { mjs: jspiJs, wasm: jspiWasm };
      ort.env.wasm.numThreads = 1;
      const session = await ort.InferenceSession.create(data, { executionProviders: ["webgpu"] });
      const ready: Runner = { ort, session, backend: { name: "webgpu" } };
      await run(ready, model, input); // the first run compiles the shaders, so its time would mislead
      return ready;
    } catch (error) {
      console.info("WebGPU did not work, using WebAssembly:", error);
    }
  }
  const ort = (await import("onnxruntime-web/wasm")) as unknown as typeof Ort;
  const threads = self.crossOriginIsolated ? Math.min(8, Math.max(1, navigator.hardwareConcurrency >> 1)) : 1;
  ort.env.wasm.wasmPaths = { mjs: wasmJs, wasm: wasmWasm };
  ort.env.wasm.numThreads = threads;
  const session = await ort.InferenceSession.create(data, { executionProviders: ["wasm"] });
  return { ort, session, backend: { name: "wasm", threads } };
}

async function run({ ort, session }: Runner, model: Model, input: Uint8Array): Promise<Float32Array> {
  const side = Math.sqrt(input.length);
  const values = Float32Array.from(input, (byte) => byte / 255);
  const image = new ort.Tensor("float32", values, [1, 1, side, side]);
  const output = await session.run({ [model.input.name]: image });
  return (await output[model.output.name].getData()) as Float32Array;
}

self.onmessage = async ({ data: { model, url, input } }: MessageEvent<Request>) => {
  try {
    runner ??= start(model, url, input);
    const ready = await runner;
    tell({ type: "running" });
    const begin = performance.now();
    const logits = await run(ready, model, input);
    const ms = performance.now() - begin;
    const { mask, confidence } = decodeLogits(logits, input.length);
    tell({ type: "done", mask, confidence, ms, backend: ready.backend }, [mask.buffer, confidence.buffer]);
  } catch (error) {
    runner = null;
    tell({ type: "error", message: String(error) });
  }
};
