import { authHeaders } from "./auth";
import type { AnswerEvent, MemoryChange, StageEvent } from "./types";

export class ApiError extends Error {}

async function fail(res: Response): Promise<never> {
  const body = await res.json().catch(() => null);
  const detail = typeof body?.detail === "string" ? body.detail : null;
  if (res.status === 429) throw new ApiError("You've asked a lot of questions in a short time. Wait a few minutes, then ask again.");
  throw new ApiError(detail ?? `The server returned an error (${res.status}). Try again.`);
}

export async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, { signal, headers: await authHeaders() });
  return res.ok ? ((await res.json()) as T) : fail(res);
}

async function send(method: string, path: string, body?: unknown): Promise<void> {
  const headers = { ...(await authHeaders()), ...(body === undefined ? {} : { "Content-Type": "application/json" }) };
  const res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!res.ok) await fail(res);
}
export const postJSON = (path: string, body: unknown) => send("POST", path, body);
export const put = (path: string, body?: unknown) => send("PUT", path, body);
export const del = (path: string) => send("DELETE", path);

type ChatHandlers = { onStage: (s: StageEvent) => void; onAnswer: (a: AnswerEvent) => void; onMemory: (m: MemoryChange) => void };
type ChatRequest = { session_id: string; message: string; pipeline: string; scope: "law" | "uploads" };

/**
 * POST /api/chat and read its Server-Sent Events (EventSource can't POST). Settles when the answer arrives, or rejects.
 * Memory is updated after the answer, so the rest of the stream is read without holding up the next question.
 */
export async function chat(req: ChatRequest, on: ChatHandlers): Promise<void> {
  const res = await fetch("/api/chat", { method: "POST", headers: { ...(await authHeaders()), "Content-Type": "application/json" }, body: JSON.stringify(req) });
  if (!res.ok || !res.body) return fail(res);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  /** Reads until an answer arrives (true) or the stream ends (false). */
  const read = async (): Promise<boolean> => {
    for (;;) {
      for (let end = buffer.indexOf("\n\n"); end >= 0; end = buffer.indexOf("\n\n")) {
        const frame = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const event = /^event: (.*)$/m.exec(frame)?.[1];
        const data = /^data: (.*)$/m.exec(frame)?.[1];
        if (!data) continue;
        if (event === "stage") on.onStage(JSON.parse(data));
        else if (event === "memory") on.onMemory(JSON.parse(data));
        else if (event === "error") throw new ApiError(JSON.parse(data).detail);
        else if (event === "answer") {
          on.onAnswer(JSON.parse(data));
          return true;
        }
      }
      const { value, done } = await reader.read();
      if (done) return false;
      buffer += value;
    }
  };
  if (!(await read())) throw new ApiError("The connection closed before an answer arrived. Ask again.");
  read().catch(() => {}); // the answer is already shown; a lost memory notice changes nothing
}
