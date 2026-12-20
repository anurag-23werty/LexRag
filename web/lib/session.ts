// The session id ties a browser to its conversation and uploads on the server. Storage can be blocked, so every
// access is guarded and the app still works for the current visit.
export function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
export function write(key: string, value: string | null): void {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    /* private mode */
  }
}

let current: string | null = null;
export function sessionId(): string {
  current ??= read("lexrag.session");
  if (!current) {
    current = crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
    write("lexrag.session", current);
  }
  return current;
}
/** Continue a saved conversation: the Ask page picks both up when it opens. */
export function openSession(id: string, thread: unknown[]): void {
  current = id;
  write("lexrag.session", id);
  write("lexrag.thread", JSON.stringify(thread));
}
export function newSession(): void {
  current = null;
  write("lexrag.session", null);
  write("lexrag.thread", null);
}
