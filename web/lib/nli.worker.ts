/// <reference lib="webworker" />
/**
 * The NLI check, run in the reader's browser: the same pinned model and threshold as lexrag/generation/nli.py, which
 * the live server can't afford to run. Files come from Hugging Face at a fixed revision, are checked against their
 * SHA-256 and kept in the browser's cache, so the 96 MB download happens once.
 */
import * as ort from "onnxruntime-web/wasm";
import { Tokenizer } from "@huggingface/tokenizers";

const REPO = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary";
const REVISION = "b80e2b3219194b8685948dedfb73d594ed088732";
const FILES = {
  model: { path: "onnx/model_quantized.onnx", bytes: 87246195, sha256: "7a2d2f5608a8ee0a8a098d6efe4f9f14a14e210c4994cf7ec45110b423287ef9" },
  tokenizer: { path: "tokenizer.json", bytes: 8656646, sha256: "05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202" },
};
const TOTAL = FILES.model.bytes + FILES.tokenizer.bytes;
const CACHE = `lexrag-nli-${REVISION.slice(0, 12)}`;
const ENTAILMENT = 0; // id2label: 0 entailment, 1 not_entailment

/** parts: what must each be entailed by some window (a two-section sentence is split, see nli.parts). */
export type Request = { items: { parts: string[]; windows: string[] }[] };
export type Reply =
  | { type: "download"; loaded: number; total: number }
  | { type: "check"; done: number; total: number }
  | { type: "scores"; scores: number[] }
  | { type: "error"; message: string };

const post = (r: Reply) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(r);
let loaded = 0;

async function hex(buf: ArrayBuffer): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", buf));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchChecked(f: (typeof FILES)["model"]): Promise<ArrayBuffer> {
  const url = `https://huggingface.co/${REPO}/resolve/${REVISION}/${f.path}`;
  const cache = typeof caches === "undefined" ? null : await caches.open(CACHE).catch(() => null);
  const hit = await cache?.match(url);
  if (hit) {
    const buf = await hit.arrayBuffer();
    if ((await hex(buf)) === f.sha256) {
      post({ type: "download", loaded: (loaded += f.bytes), total: TOTAL });
      return buf;
    }
    await cache?.delete(url);
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Hugging Face returned ${res.status} for ${f.path}`);
  const parts: Uint8Array[] = [];
  const reader = res.body.getReader();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    parts.push(value);
    post({ type: "download", loaded: (loaded += value.length), total: TOTAL });
  }
  const buf = await new Blob(parts as BlobPart[]).arrayBuffer();
  if ((await hex(buf)) !== f.sha256) throw new Error(`${f.path} did not match its known checksum, so it was not used`);
  await cache?.put(url, new Response(buf)).catch(() => {}); // a full disk only costs a second download
  return buf;
}

let ready: Promise<{ tok: Tokenizer; session: ort.InferenceSession }> | null = null;

function load() {
  ready ??= (async () => {
    loaded = 0;
    const [model, tokenizer] = await Promise.all([fetchChecked(FILES.model), fetchChecked(FILES.tokenizer)]);
    const tok = new Tokenizer(JSON.parse(new TextDecoder().decode(tokenizer)), {});
    const session = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ["wasm"] });
    return { tok, session };
  })().catch((e) => {
    ready = null; // let the reader try again
    throw e;
  });
  return ready;
}

const int64 = (xs: number[]) => new ort.Tensor("int64", BigInt64Array.from(xs, BigInt), [1, xs.length]);

/** P(entailment) for one pair. One pair per run, as on the server: batching shifts the int8 model's scores. */
async function entailment(tok: Tokenizer, session: ort.InferenceSession, premise: string, hypothesis: string) {
  const e = tok.encode(premise, { text_pair: hypothesis, truncation: true, max_length: 512 });
  const out = await session.run({ input_ids: int64(e.ids), attention_mask: int64(e.attention_mask) });
  const [a = 0, b = 0] = out[session.outputNames[0] ?? ""]?.data as Float32Array;
  const logit = ENTAILMENT === 0 ? a - b : b - a;
  return 1 / (1 + Math.exp(-logit)); // softmax over two labels
}

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  try {
    const { tok, session } = await load();
    const total = data.items.reduce((n, it) => n + it.parts.length * it.windows.length, 0);
    let done = 0;
    const scores: number[] = [];
    for (const it of data.items) {
      let weakest = 1;
      for (const part of it.parts) {
        let best = 0; // one window that says it is enough
        for (const w of it.windows) {
          best = Math.max(best, await entailment(tok, session, w, part));
          post({ type: "check", done: ++done, total });
        }
        weakest = Math.min(weakest, best);
      }
      scores.push(weakest);
    }
    post({ type: "scores", scores });
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
