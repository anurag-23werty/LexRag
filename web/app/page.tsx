"use client";
import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { AnswerView } from "@/components/Answer";
import { Provision } from "@/components/Provision";
import { Statute } from "@/components/Statute";
import Link from "next/link";
import { ACTS, splitRef } from "@/lib/acts";
import { chat, del, getJSON } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { newSession, read, sessionId, write } from "@/lib/session";
import type { ActId, AnswerEvent, Citation, MemoryChange, StageEvent } from "@/lib/types";

type Scope = "law" | "uploads";
interface Turn {
  id: number;
  question: string;
  scope: Scope;
  stages: StageEvent[];
  data?: AnswerEvent;
  error?: string;
  memory?: MemoryChange;
}
type Page = { quotes: string[] } & ({ act: ActId; slug: string } | { title: string; body: string });

const EXAMPLES = [
  "How soon must an arrested person be brought before a magistrate?",
  "What is the punishment for theft?",
  "Is an electronic record admissible as evidence?",
  "Can the police search a house without a warrant?",
];
const FIRST_PAGE: Page = {
  act: "constitution",
  slug: "article-22",
  quotes: ["shall be produced before the nearest magistrate within a period of twenty-four hours of such arrest"],
};
const METHODS: Record<string, string> = { production: "Standard", full: "Thorough, slower", baseline: "Basic, no quotes" };
const NARROW = "(max-width: 900px)";

const actNames = (ids: string[]) => ids.map((id) => ACTS.find((a) => a.id === id)?.short ?? id).join(" and ");

function describe(s: StageEvent, turn: Turn): string | null {
  switch (s.node) {
    case "contextualize":
      return s.standalone && s.standalone !== turn.question ? `Understood as: ${s.standalone}` : null;
    case "plan":
      if (s.route === "chitchat") return null;
      if (turn.scope === "uploads") return "Searching your documents";
      return s.acts?.length ? `Searching the ${actNames(s.acts)}` : "Searching all four acts";
    case "retrieve":
      return s.top?.length ? (turn.scope === "uploads" ? "Found passages in your documents" : `Found ${s.top.slice(0, 3).join("; ")}`) : "Found nothing that matches";
    case "grade":
      return s.relevant == null ? null : `${s.relevant} of ${s.of} passages are relevant`;
    case "rewrite":
      return s.query ? `Searching again for: ${s.query}` : null;
    case "generate":
      return "Writing the answer and checking its quotes";
    default:
      return null;
  }
}

function Progress({ turn }: { turn: Turn }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setSlow(true), 8000);
    return () => clearTimeout(t);
  }, []);
  const lines = turn.stages.map((s) => describe(s, turn)).filter((x): x is string => !!x);
  return (
    <div className="progress" role="status">
      {lines.length ? lines.map((l, i) => <p key={i}>{l}</p>) : <p>Sending your question</p>}
      {slow && <p className="aside">Still working. The first question after a quiet spell can take up to a minute while the server starts.</p>}
    </div>
  );
}

/** Says when saved details were considered or changed, so memory never works unseen. */
function Remembered({ used, change }: { used: boolean; change?: MemoryChange }) {
  if (!used && !change) return null;
  return (
    <p className="aside remembered" role="status">
      {used && "This answer took your saved details into account. "}
      {!!change?.saved.length && `Remembered: ${change.saved.join("; ")}. `}
      {!!change?.forgotten && `Forgot ${change.forgotten} saved ${change.forgotten === 1 ? "detail" : "details"}. `}
      <Link href="/account/#memory">See or delete them</Link>
    </p>
  );
}

export default function Ask() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [ready, setReady] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [scope, setScope] = useState<Scope>("law");
  const [method, setMethod] = useState("production");
  const [methods, setMethods] = useState<string[]>(["production"]);
  const [page, setPage] = useState<Page>(FIRST_PAGE);
  const [sheet, setSheet] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [stuck, setStuck] = useState(false);
  const signedIn = useAuth().status === "in";
  const box = useRef<HTMLTextAreaElement>(null);
  const pane = useRef<HTMLElement>(null);
  const close = useRef<HTMLButtonElement>(null);
  const opener = useRef<HTMLElement | null>(null);
  const last = useRef<HTMLElement>(null);

  useEffect(() => {
    try {
      const saved = JSON.parse(read("lexrag.thread") ?? "[]") as Turn[];
      const kept = saved.map((t) => (t.data || t.error ? t : { ...t, error: "You left before the answer arrived. Ask again to get it." }));
      setTurns(kept);
      const lastData = kept.at(-1)?.data;
      const first = lastData?.answer.citations[0];
      if (lastData && first) setPage(pageFor(lastData, first));
    } catch {
      write("lexrag.thread", null);
    }
    if (new URLSearchParams(location.search).get("in") === "documents") setScope("uploads");
    setReady(true);
    getJSON<{ default_pipeline: string; pipelines: { name: string }[] }>("/api/config")
      .then((c) => {
        const names = c.pipelines.map((p) => p.name);
        setMethods([c.default_pipeline, ...names.filter((n) => n !== c.default_pipeline)]);
        setMethod(c.default_pipeline);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (ready) write("lexrag.thread", turns.length ? JSON.stringify(turns.slice(-20)) : null);
  }, [turns, ready]);

  const count = turns.length;
  useEffect(() => {
    if (busy && count) last.current?.scrollIntoView({ block: "start" });
  }, [count, busy]);

  const toQuote = useCallback(() => {
    const el = pane.current;
    if (!el) return;
    const m = el.querySelector("mark");
    const top = m ? m.getBoundingClientRect().top - el.getBoundingClientRect().top + el.scrollTop : 0;
    // a quote near the start can be read with the heading still in view
    el.scrollTo({ top: top < el.clientHeight * 0.7 ? 0 : top - el.clientHeight * 0.3 });
  }, []);

  const closeSheet = useCallback(() => setSheet(false), []);

  useEffect(() => {
    if (!sheet) return;
    close.current?.focus();
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && closeSheet();
    const wide = matchMedia(NARROW);
    const onWide = () => !wide.matches && setSheet(false);
    document.addEventListener("keydown", onKey);
    wide.addEventListener("change", onWide);
    document.body.classList.add("locked");
    return () => {
      document.removeEventListener("keydown", onKey);
      wide.removeEventListener("change", onWide);
      document.body.classList.remove("locked");
      opener.current?.focus({ preventScroll: true }); // runs after the page behind is usable again
    };
  }, [sheet, closeSheet]);

  const open = useCallback((data: AnswerEvent, c: Citation, from: HTMLElement) => {
    opener.current = from;
    setPage(pageFor(data, c));
    if (matchMedia(NARROW).matches) setSheet(true);
  }, []);

  const ask = async (question: string) => {
    if (busy || !question.trim()) return;
    const id = Date.now();
    const update = (f: (t: Turn) => Turn) => setTurns((ts) => ts.map((t) => (t.id === id ? f(t) : t)));
    setBusy(true);
    setText("");
    setConfirming(false);
    setTurns((ts) => [...ts, { id, question: question.trim(), scope, stages: [] }]);
    try {
      await chat(
        { session_id: sessionId(), message: question.trim(), pipeline: method, scope },
        {
          onStage: (s) => update((t) => ({ ...t, stages: [...t.stages, s] })),
          onAnswer: (data) => {
            update((t) => ({ ...t, data }));
            const first = data.answer.citations[0];
            if (first) setPage(pageFor(data, first));
          },
          onMemory: (memory) => update((t) => ({ ...t, memory })),
        },
      );
    } catch (e) {
      const message = e instanceof TypeError ? "Could not reach the server. Check your connection and ask again." : (e as Error).message;
      update((t) => (t.data ? t : { ...t, error: message }));
    } finally {
      setBusy(false);
      if (!matchMedia(NARROW).matches) box.current?.focus({ preventScroll: true });
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void ask(text);
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void ask(text);
    }
  };
  const startOver = async () => {
    setStuck(false);
    if (!signedIn) {
      setBusy(true);
      try {
        await del(`/api/conversations/${sessionId()}`);
      } catch {
        setStuck(true);
        return;
      } finally {
        setBusy(false);
      }
    }
    newSession();
    setTurns([]);
    setPage(FIRST_PAGE);
    setConfirming(false);
    setScope("law");
  };

  return (
    <div className="ask">
      <main id="main" inert={sheet}>
        {ready && !count && (
          <section className="intro">
            <h1>Ask what the law says</h1>
            <p>
              Answers come from the Constitution, the BNS, the BNSS and the BSA, with the section they rely on open to read.
              If the acts don’t cover your question, you’ll be told so.
            </p>
            <h2>Try one of these</h2>
            <ul>
              {EXAMPLES.map((q) => (
                <li key={q}>
                  <button type="button" onClick={() => ask(q)} disabled={busy}>{q}</button>
                </li>
              ))}
            </ul>
          </section>
        )}
        {turns.map((t, i) => (
          <article key={t.id} className="turn-qa" ref={i === count - 1 ? last : undefined}>
            <h2>{t.question}</h2>
            {t.data ? (
              <>
                <AnswerView data={t.data} open={open} />
                <Remembered used={!!t.data.trace.memory} change={t.memory} />
              </>
            ) : t.error ? (
              <div className="notice" role="alert">
                <p>{t.error}</p>
                <button type="button" className="plain" disabled={busy} onClick={() => { setTurns((ts) => ts.filter((x) => x.id !== t.id)); void ask(t.question); }}>
                  Ask again
                </button>
              </div>
            ) : (
              <Progress turn={t} />
            )}
          </article>
        ))}
        <form className="composer" onSubmit={submit}>
          <label htmlFor="q" className="hidden">Your question</label>
          <div className="field">
            <textarea id="q" ref={box} rows={1} maxLength={2000} value={text} onChange={(e) => setText(e.target.value)} onKeyDown={onKey}
              placeholder={count ? "Ask a follow-up" : "Type your question"} />
            <button type="submit" disabled={busy}>Ask</button>
          </div>
          <div className="options">
            <label>
              <span>Search in</span>
              <select value={scope} onChange={(e) => setScope(e.target.value as Scope)}>
                <option value="law">the four acts</option>
                <option value="uploads">my documents</option>
              </select>
            </label>
            <label>
              <span>Method</span>
              <select value={method} onChange={(e) => setMethod(e.target.value)}>
                {methods.map((m) => <option key={m} value={m}>{METHODS[m] ?? m}</option>)}
              </select>
            </label>
            {count > 0 && !confirming && (
              <button type="button" className="plain" disabled={busy} onClick={() => setConfirming(true)}>Start over</button>
            )}
            <span className="aside">Not legal advice.</span>
          </div>
          {confirming && (
            <p className="confirm" role="alert">
              {stuck ? "That didn’t go through, so nothing was deleted. Try again."
                : signedIn ? "This conversation stays in your account, with its documents until they expire."
                : "This deletes the conversation and any documents you uploaded."}
              <button type="button" className="second" disabled={busy} onClick={() => void startOver()}>{signedIn ? "Start a new one" : "Delete and start over"}</button>
              <button type="button" className="plain" onClick={() => setConfirming(false)}>Keep it</button>
            </p>
          )}
        </form>
      </main>
      <aside ref={pane} className={sheet ? "page open" : "page"} aria-label="Source text" tabIndex={-1}
        {...(sheet ? { role: "dialog", "aria-modal": true } : {})}>
        <button type="button" ref={close} className="close" onClick={closeSheet}>Back to the answer</button>
        {ready && ("act" in page ? (
          <Provision act={page.act} slug={page.slug} quotes={page.quotes} onLoaded={toQuote}
            onGo={(slug) => setPage({ act: page.act, slug, quotes: [] })} />
        ) : (
          <article className="provision">
            <header>
              <p className="act">From your documents</p>
              <h2>{page.title}</h2>
            </header>
            <Statute body={page.body} quotes={page.quotes} />
          </article>
        ))}
      </aside>
    </div>
  );
}

function pageFor(data: AnswerEvent, c: Citation): Page {
  const at = splitRef(c.ref);
  const same = data.answer.citations.filter((x) => (at ? x.ref === c.ref : x.marker === c.marker));
  const quotes = same.map((x) => x.quote);
  if (at) return { ...at, quotes };
  const source = data.sources.find((s) => s.n === c.marker);
  return { title: c.reference, body: source?.content ?? c.quote, quotes };
}
