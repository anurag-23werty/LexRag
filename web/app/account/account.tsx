"use client";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { del, getJSON, put } from "@/lib/api";
import { removeAccount, signIn, signOut, useAuth } from "@/lib/auth";
import { newSession, openSession, read, sessionId } from "@/lib/session";
import type { Memory, SavedConversation, SavedMessage } from "@/lib/types";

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
  const [memory, setMemory] = useState<Memory | null>(null);
  const [problem, setProblem] = useState("");
  const [done, setDone] = useState("");
  const [asking, setAsking] = useState<string | null>(null); // a conversation id, "all", or "memory"
  const [busy, setBusy] = useState(false);
  const uid = auth.status === "in" ? auth.account.uid : null;

  const load = useCallback(async () => {
    const [{ conversations }, saved] = await Promise.all([
      getJSON<{ conversations: SavedConversation[] }>("/api/conversations"),
      getJSON<Memory>("/api/memory"),
    ]);
    setList(conversations);
    setMemory(saved);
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
    setMemory(null);
    if (uid) load().catch(() => setProblem("Your account could not be loaded. Reload the page to try again."));
  }, [uid, load]);

  // the link under an answer points here, and the section only exists once the list has loaded
  const loaded = !!memory;
  useEffect(() => {
    if (loaded && location.hash === "#memory") document.getElementById("memory")?.scrollIntoView();
  }, [loaded]);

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
      setMemory(await getJSON<Memory>("/api/memory")); // details from that conversation went with it
    });
  const switchMemory = (on: boolean) =>
    run("Memory could not be changed. Try again.", async () => {
      await put("/api/memory", { on });
      setMemory((m) => m && { ...m, on });
    });
  const forget = (id?: number) =>
    run("That could not be deleted. Try again.", async () => {
      await del(id === undefined ? "/api/memory" : `/api/memory/${id}`);
      setAsking(null);
      setMemory((m) => m && { ...m, facts: id === undefined ? [] : m.facts.filter((f) => f.id !== id) });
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
                  Delete this conversation, its documents and anything remembered from it?
                  <button type="button" className="second" disabled={busy} onClick={() => remove(c.id)}>Delete it</button>
                  <button type="button" className="plain" onClick={() => setAsking(null)}>Keep it</button>
                </p>
              )}
            </li>
          ))}
        </ul>
      )}
      <h2 id="memory">What LexRAG remembers about you</h2>
      {!memory ? !problem && <p className="waiting" role="status">Loading</p> : (
        <>
          <p>
            {memory.on
              ? "Memory is on. When you mention something about your own situation, such as being a tenant or the stage of a case, it is saved here and considered when you next ask about yourself."
              : "Memory is off. Turn it on to have LexRAG save details you mention about your own situation, such as being a tenant or the stage of a case, and consider them when you next ask about yourself."}
          </p>
          {memory.facts.length > 0 && (
            <ul className="files saved">
              {memory.facts.map((f) => (
                <li key={f.id}>
                  <span className="fact">{f.fact}</span>
                  <span>
                    {day.format(new Date(f.updated_at))}
                    <button type="button" className="plain" disabled={busy} aria-label={`Delete: ${f.fact}`} onClick={() => forget(f.id)}>Delete</button>
                  </span>
                </li>
              ))}
            </ul>
          )}
          {memory.on && !memory.facts.length && <p>Nothing saved yet.</p>}
          {!memory.on && memory.facts.length > 0 && <p>These are kept but not used. Delete them if you no longer want them stored.</p>}
          <p className="aside">
            Saved details are sent to the AI services that write the answers. LexRAG is set to leave out names, contact details and ID numbers, but check the list: it can make mistakes.
          </p>
          {asking === "memory" ? (
            <p className="confirm" role="alert">
              Delete all saved details?
              <button type="button" className="second" disabled={busy} onClick={() => forget()}>Delete them</button>
              <button type="button" className="plain" onClick={() => setAsking(null)}>Keep them</button>
            </p>
          ) : (
            <p className="row">
              <button type="button" className="second" disabled={busy} onClick={() => switchMemory(!memory.on)}>{memory.on ? "Turn off memory" : "Turn on memory"}</button>
              {memory.facts.length > 0 && <button type="button" className="plain" disabled={busy} onClick={() => setAsking("memory")}>Delete all details</button>}
            </p>
          )}
        </>
      )}
      <h2>Delete your data</h2>
      <p>This removes your account, every saved conversation, everything remembered about you and any documents still stored. It can’t be undone.</p>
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
