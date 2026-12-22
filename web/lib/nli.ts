import type { AnswerEvent } from "./types";
import type { Reply, Request } from "./nli.worker";

export const THRESHOLD = 0.2; // as in lexrag/generation/nli.py: below this, a sentence is flagged
const WINDOW = 180;
const STRIDE = 90;

/** Long sections are read in overlapping windows of words, as on the server. */
export function windows(text: string): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length <= WINDOW) return [text];
  const out: string[] = [];
  for (let i = 0; i < words.length - WINDOW + STRIDE; i += STRIDE) out.push(words.slice(i, i + WINDOW).join(" "));
  return out;
}

export type Progress = { step: "download" | "check"; done: number; total: number };

let worker: Worker | null = null;

/** Scores each sentence the server left for the model; returns the ones it doesn't find in their sections. */
export function checkInBrowser(data: AnswerEvent, onProgress: (p: Progress) => void): Promise<string[]> {
  const pending = (data.answer.to_check ?? [])
    .map((c) => ({
      sentence: c.sentence,
      parts: c.parts?.length ? c.parts : [c.sentence],
      windows: c.sources.flatMap((n) => {
        const s = data.sources.find((x) => x.n === n);
        return s ? windows(s.content) : [];
      }),
    }))
    .filter((it) => it.windows.length);
  if (!pending.length) return Promise.resolve([]);
  worker ??= new Worker(new URL("./nli.worker.ts", import.meta.url), { type: "module" });
  const w = worker;
  return new Promise((resolve, reject) => {
    w.onmessage = ({ data: r }: MessageEvent<Reply>) => {
      if (r.type === "download") onProgress({ step: "download", done: r.loaded, total: r.total });
      else if (r.type === "check") onProgress({ step: "check", done: r.done, total: r.total });
      else if (r.type === "error") reject(new Error(r.message));
      else resolve(pending.filter((_, i) => (r.scores[i] ?? 1) < THRESHOLD).map((it) => it.sentence));
    };
    w.onerror = (e) => reject(new Error(e.message || "The model could not start in this browser."));
    w.postMessage({ items: pending.map(({ parts, windows }) => ({ parts, windows })) } satisfies Request);
  });
}
