"use client";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { del, getJSON, put } from "@/lib/api";
import { removeAccount, signIn, signOut, useAuth } from "@/lib/auth";
import { newSession, openSession, read, sessionId } from "@/lib/session";
import type { SavedConversation, SavedMessage } from "@/lib/types";

const day = new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "short", year: "numeric" });

/** Pair each saved question with its answer, in the form the Ask page keeps. */
function toThread(messages: SavedMessage[]) {
  return messages.filter((m) => m.role === "user").map((q) => {
    const a = messages.find((m) => m.role === "assistant" && m.trace_id === q.trace_id);
    const base = { id: q.id, question: q.content, scope: "law", stages: [] };
    if (!a?.answer) return { ...base, error: "No answer was saved for this question." };
    return { ...base, data: { message_id: a.id, answer: a.answer, sources: [], trace: a.trace ?? {}, pipeline: a.pipeline, latency_ms: a.latency_ms ?? 0 } };
  });
}

export function AccountPage() {
  const auth = useAuth();
  const router = useRouter();
  const [list, setList] = useState<SavedConversation[] | null>(null);
  const [problem, setProblem] = useState("");
  const [done, setDone] = useState("");
  const [asking, setAsking] = useState<string | null>(null); // a conversation id, or "all"
  const [busy, setBusy] = useState(false);
  const uid = auth.status === "in" ? auth.account.uid : null;

  const load = useCallback(async () => {
    const { conversations } = await getJSON<{ conversations: SavedConversation[] }>("/api/conversations");
    setList(conversations);
  }, []);
  /** One action at a time, with what to say if it fails. */
  const run = async (failed: string, action: () => Promise<void>) => {
    setBusy(true);
    setProblem("");
    setDone("");
    try {
      await action();
    } catch {
      setProblem(failed);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    setList(null);
    if (uid) load().catch(() => setProblem("Your conversations could not be loaded. Reload the page to try again."));
  }, [uid, load]);

  const enter = async () => {
    setBusy(true);
    setProblem("");
    setDone("");
    try {
      await signIn();
    } catch (e) {
      const code = (e as { code?: string }).code ?? "";
      if (code === "auth/popup-blocked") setProblem("Your browser blocked the Google window. Allow pop-ups for this site, then try again.");
      else if (!/popup-closed|cancelled-popup/.test(code)) setProblem("Sign-in did not work. Try again in a minute.");
      setBusy(false);
      return;
    }
    try {
      if (read("lexrag.thread")) {
        await put(`/api/conversations/${sessionId()}`);
        await load();
      }
    } catch {
      setProblem("You are signed in, but the conversation you had open could not be saved to your account.");
    }
    setBusy(false);
  };
  const open = (id: string) =>
    run("That conversation could not be opened. Try again.", async () => {
      const { messages } = await getJSON<{ messages: SavedMessage[] }>(`/api/conversations/${id}`);
      openSession(id, toThread(messages));
      router.push("/");
    });
  const remove = (id: string) =>
    run("That conversation could not be deleted. Try again.", async () => {
      await del(`/api/conversations/${id}`);
      if (sessionId() === id) newSession();
      setAsking(null);
      setList((l) => l?.filter((c) => c.id !== id) ?? null);
    });
  const removeAll = () =>
    run("Your data could not be deleted. Try again.", async () => {
      await del("/api/me");
      setAsking(null);
      setDone((await removeAccount())
        ? "Your account, conversations and documents are deleted."
        : "Your conversations and documents are deleted. Google sign-in still has a record of your account: sign in and delete again to remove it.");
    });

  if (auth.status === "loading") return <main id="main" className="sheet"><h1>Your account</h1><p className="waiting" role="status">Loading</p></main>;
  if (auth.status !== "in")
    return (
      <main id="main" className="sheet">
        <h1>Keep your conversations</h1>
        {auth.status === "out" ? (
          <>
            <p>Sign in to come back to your questions and answers later, on any device. You can ask questions without an account.</p>
            <p className="row"><button type="button" className="button" disabled={busy} onClick={enter}>Continue with Google</button></p>
            <p className="aside">LexRAG saves your questions and answers until you delete them. Your name and email stay with Google’s sign-in service.</p>
          </>
        ) : auth.status === "off" ? <p>Sign-in is not set up on this site. You can ask questions without an account.</p>
          : <p className="notice">Sign-in could not be loaded. Check your connection and reload the page.</p>}
        <div aria-live="polite">
          {done && <p className="row">{done}</p>}
          {problem && <p className="notice">{problem}</p>}
        </div>
      </main>
    );

  return (
    <main id="main" className="sheet">
      <h1>Your account</h1>
      <p className="who">
        <span>Signed in as {auth.account.email ?? auth.account.name ?? "a Google user"}</span>
        <button type="button" className="plain" disabled={busy} onClick={() => run("Sign-out did not work. Try again.", signOut)}>Sign out</button>
      </p>
      <div aria-live="polite">{problem && <p className="notice">{problem}</p>}</div>
      <h2>Saved conversations</h2>
      {!list ? !problem && <p className="waiting" role="status">Loading</p> : !list.length ? (
        <p>Nothing saved yet. Questions you ask while signed in appear here.</p>
      ) : (
        <ul className="files saved">
          {list.map((c) => (
            <li key={c.id}>
              <button type="button" className="cite" disabled={busy} onClick={() => open(c.id)}>{c.title ?? "Untitled"}</button>
              <span>
                {c.questions} {c.questions === 1 ? "question" : "questions"}, {day.format(new Date(c.updated_at))}
                {asking !== c.id && <button type="button" className="plain" disabled={busy} aria-label={`Delete: ${c.title ?? "Untitled"}`} onClick={() => setAsking(c.id)}>Delete</button>}
              </span>
              {asking === c.id && (
                <p className="confirm" role="alert">
                  Delete this conversation and its documents?
                  <button type="button" className="second" disabled={busy} onClick={() => remove(c.id)}>Delete it</button>
                  <button type="button" className="plain" onClick={() => setAsking(null)}>Keep it</button>
                </p>
              )}
            </li>
          ))}
        </ul>
      )}
      <h2>Delete your data</h2>
      <p>This removes your account, every saved conversation and any documents still stored. It can’t be undone.</p>
      {asking === "all" ? (
        <p className="confirm" role="alert">
          Delete everything for good?
          <button type="button" className="second" disabled={busy} onClick={removeAll}>Delete everything</button>
          <button type="button" className="plain" onClick={() => setAsking(null)}>Keep my account</button>
        </p>
      ) : <p className="row"><button type="button" className="second" disabled={busy} onClick={() => setAsking("all")}>Delete my data</button></p>}
    </main>
  );
}
