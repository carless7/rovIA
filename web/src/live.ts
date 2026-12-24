/** The page's side of the network: starts the worker the first time it is needed. */

import type { Model } from "./data.ts";
import type { Backend, Reply, Request } from "./live.worker.ts";

export interface LiveResult {
  mask: Uint8Array;
  confidence: Uint8Array;
  ms: number;
  backend: Backend;
}

export type Progress = { step: "download"; share: number } | { step: "starting" | "running" };

/** Size of the runtime that is downloaded with the model, in bytes: the larger of the two builds we ship. */
export const RUNTIME_BYTES = 17_920_659;

let worker: Worker | null = null;

/** One photo at a time: the page disables the button meanwhile. */
export function runLive(model: Model, input: Uint8Array, onProgress: (progress: Progress) => void): Promise<LiveResult> {
  const running = (worker ??= new Worker(new URL("./live.worker.ts", import.meta.url), { type: "module" }));
  return new Promise((resolve, reject) => {
    const stop = (message: string): void => {
      running.terminate();
      worker = null;
      reject(new Error(message));
    };
    running.onerror = (event) => stop(event.message || "the worker could not start");
    running.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (data.type === "done") resolve(data);
      else if (data.type === "error") stop(data.message);
      else if (data.type === "download") onProgress({ step: "download", share: data.share });
      else onProgress({ step: data.type });
    };
    // The version in the address lets browsers keep the file for a year and still get the next one.
    const version = encodeURIComponent(`${model.version}-${model.bytes}`);
    const request: Request = { model, url: `/model/${model.file}?v=${version}`, input };
    running.postMessage(request);
  });
}
