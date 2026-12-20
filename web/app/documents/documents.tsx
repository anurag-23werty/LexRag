"use client";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState, type DragEvent } from "react";
import { getJSON } from "@/lib/api";
import { authHeaders } from "@/lib/auth";
import { sessionId } from "@/lib/session";
import type { UploadedDoc } from "@/lib/types";

const STATUS = { indexing: "Reading the file", ready: "Ready", failed: "Failed" } as const;

export function Documents() {
  const [docs, setDocs] = useState<UploadedDoc[] | null>(null);
  const [problems, setProblems] = useState<string[]>([]);
  const [sending, setSending] = useState(false);
  const [over, setOver] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  const refresh = useCallback(async () => {
    clearTimeout(timer.current);
    try {
      const { documents } = await getJSON<{ documents: UploadedDoc[] }>(`/api/uploads?session_id=${encodeURIComponent(sessionId())}`);
      setDocs(documents);
      if (documents.some((d) => d.status === "indexing")) timer.current = setTimeout(refresh, 2000);
    } catch {
      setDocs((d) => d ?? []);
      setProblems(["Your documents could not be loaded. Reload the page to try again."]);
    }
  }, []);

  useEffect(() => {
    void refresh();
    return () => clearTimeout(timer.current);
  }, [refresh]);

  const upload = async (files: FileList | null) => {
    if (!files?.length || sending) return;
    const form = new FormData();
    form.append("session_id", sessionId());
    for (const f of files) form.append("files", f);
    setSending(true);
    setProblems([]);
    try {
      const res = await fetch("/api/upload", { method: "POST", headers: await authHeaders(), body: form });
      const body = await res.json().catch(() => ({}));
      const rejected: { filename: string; error: string }[] = body.rejected ?? body.detail?.rejected ?? [];
      const reason = typeof body.detail === "string" ? body.detail : `The upload failed (${res.status}). Try again.`;
      if (rejected.length) setProblems(rejected.map((r) => `${r.filename} was not added: ${r.error}`));
      else if (!res.ok) setProblems([reason]);
      await refresh();
    } catch {
      setProblems(["The upload did not go through. Check your connection and try again."]);
    } finally {
      setSending(false);
    }
  };
  const drag = (on: boolean) => (e: DragEvent) => {
    e.preventDefault();
    setOver(on);
  };

  return (
    <main id="main" className="sheet">
      <h1>Your documents</h1>
      <p>Add a contract, judgment or notes and ask questions about it. Only you can search what you add, and files are deleted after 24 hours.</p>
      <label className={over ? "drop over" : "drop"} onDragOver={drag(true)} onDragEnter={drag(true)} onDragLeave={drag(false)}
        onDrop={(e) => { drag(false)(e); void upload(e.dataTransfer.files); }}>
        <input type="file" accept=".pdf,.txt,.md" multiple disabled={sending} onChange={(e) => { void upload(e.target.files); e.target.value = ""; }} />
        <strong>{sending ? "Uploading" : "Choose files or drop them here"}</strong>
        <span>PDF, TXT or MD. Up to 5 files, 20 MB and 200 pages each.</span>
      </label>
      <div aria-live="polite">
        {problems.map((p) => <p key={p} className="notice">{p}</p>)}
        {docs?.length ? (
          <ul className="files">
            {docs.map((d) => (
              <li key={d.id}>
                <span>{d.title}</span>
                <span className={d.status === "failed" ? "bad" : undefined}>
                  {STATUS[d.status]}
                  {d.status === "ready" && d.n_pages ? `, ${d.n_pages} ${d.n_pages === 1 ? "page" : "pages"}` : ""}
                  {d.status === "failed" && d.error ? `: ${d.error}` : ""}
                </span>
              </li>
            ))}
          </ul>
        ) : null}
      </div>
      {docs?.some((d) => d.status === "ready") && <Link className="button" href="/?in=documents">Ask about these documents</Link>}
    </main>
  );
}
