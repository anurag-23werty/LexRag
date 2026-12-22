"use client";
import { Fragment, useState, type FormEvent, type ReactNode } from "react";
import { postJSON } from "@/lib/api";
import { shortCite } from "@/lib/acts";
import { checkInBrowser, type Progress } from "@/lib/nli";
import type { AnswerEvent, Citation } from "@/lib/types";

type Open = (data: AnswerEvent, c: Citation, from: HTMLElement) => void;

/** Underlines the sentences that need checking: no quote covers them, or the cited section may not say what they say.
 * Either way the sentence lies whole between two citations, so it is found in one piece of text. */
function marked(text: string, a: AnswerEvent["answer"]): ReactNode {
  // a cited sentence's full stop comes after its [n], so it is in the next piece of text
  const flagged = [...(a.uncited ?? []), ...(a.unsupported ?? []).map((s) => s.replace(/[\s.;!?]+$/, ""))];
  for (const s of flagged) {
    const at = s ? text.indexOf(s) : -1;
    if (at >= 0)
      return (
        <>
          {marked(text.slice(0, at), a)}
          <span className="unquoted">{s}</span>
          {marked(text.slice(at + s.length), a)}
        </>
      );
  }
  return text;
}

/** Turns "[1]", "[1, 4]" and "[1][4]" into the sections they cite, and drops **bold** markers the model sometimes adds. */
function inline(text: string, data: AnswerEvent, open: Open): ReactNode[] {
  return text.replace(/\*\*/g, "").split(/\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)/).map((piece, i, all) => {
    if (i % 2 === 0) return <Fragment key={i}>{marked(piece, data.answer)}</Fragment>;
    const cites: Citation[] = [];
    for (const n of piece.match(/\d+/g) ?? []) {
      const c = data.answer.citations.find((x) => x.marker === Number(n));
      if (c && !cites.some((x) => x.reference === c.reference)) cites.push(c);
    }
    return (
      <Fragment key={i}>
        {cites.map((c, j) => (
          <Fragment key={j}>
            {j ? ", " : " "}
            <button type="button" className="cite" onClick={(e) => open(data, c, e.currentTarget)} title={`Open ${c.reference}`}>
              {shortCite(c.reference)}
            </button>
          </Fragment>
        ))}
        {/^[.,;:)]|^$/.test(all[i + 1] ?? "") ? "" : " "}
      </Fragment>
    );
  });
}

function Prose({ data, open }: { data: AnswerEvent; open: Open }) {
  const refused = !data.answer.answerable;
  const text = /^The provided sources do not cover this\.?$/.test(data.answer.answer.trim())
    ? "Nothing in the text that was searched answers this question, so there is no answer to give."
    : data.answer.answer;
  const out: ReactNode[] = [];
  let items: string[] = [];
  const flush = () => {
    if (items.length) out.push(<ul key={out.length}>{items.map((t, i) => <li key={i}>{inline(t, data, open)}</li>)}</ul>);
    items = [];
  };
  for (const line of text.split("\n")) {
    const bullet = /^\s*[-*•]\s+(.*)/.exec(line)?.[1];
    if (bullet) items.push(bullet);
    else {
      flush();
      if (line.trim()) out.push(<p key={out.length}>{inline(line, data, open)}</p>);
    }
  }
  flush();
  return <div className={refused ? "prose refused" : "prose"}>{out}</div>;
}

function verdict({ answer: a, pipeline, trace }: AnswerEvent): string | null {
  if (trace.route === "chitchat") return null;
  if (!a.answerable) return null; // the refusal text says it
  if (!a.citations.length)
    return pipeline === "baseline" ? "The basic method does not quote its sources. Check this answer yourself." : "This answer has no quote to back it up. Check it before relying on it.";
  if (a.dropped_citations) return "One or more quotes did not match the source and were removed. Read the sections before relying on this.";
  if (!a.grounded) return "Part of this answer has no quote behind it. Read the sections before relying on it.";
  const n = (a.uncited?.length ?? 0) + (a.unsupported?.length ?? 0);
  if (a.uncited?.length && !a.unsupported?.length)
    return `No quote was found for the underlined ${n > 1 ? "sentences" : "sentence"}. Read the sections before relying on ${n > 1 ? "them" : "it"}.`;
  if (n)
    return `The cited sections may not say what the underlined ${n > 1 ? "sentences say" : "sentence says"}. Read them before relying on ${n > 1 ? "these" : "it"}.`;
  return null;
}

function Feedback({ id }: { id: number }) {
  const [step, setStep] = useState<"ask" | "why" | "sent">("ask");
  const [error, setError] = useState("");
  const send = async (rating: 1 | -1, reason: string | null) => {
    try {
      await postJSON("/api/feedback", { message_id: id, rating, reason });
      setStep("sent");
    } catch {
      setError("Feedback was not saved. Try again.");
    }
  };
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    void send(-1, String(new FormData(e.currentTarget).get("why") ?? "").trim().slice(0, 500) || null);
  };
  return (
    <div className="feedback" aria-live="polite">
      {step === "ask" && (
        <>
          <button type="button" className="plain" onClick={() => send(1, null)}>Helpful</button>
          <button type="button" className="plain" onClick={() => setStep("why")}>Not helpful</button>
        </>
      )}
      {step === "why" && (
        <form onSubmit={submit}>
          <label>
            What was wrong? (optional)
            <input name="why" maxLength={500} autoFocus autoComplete="off" />
          </label>
          <button type="submit" className="second">Send feedback</button>
        </form>
      )}
      {step === "sent" && <span>Feedback sent.</span>}
      {error && <span className="bad">{error}</span>}
    </div>
  );
}

const MB = (n: number) => Math.round(n / 1e6);

/** Runs the NLI model in the browser on the sentences the server left for it (the live server is too small to). */
function ModelCheck({ data, onFlags }: { data: AnswerEvent; onFlags: (s: string[]) => void }) {
  const [state, setState] = useState<"idle" | "running" | "done" | "failed">("idle");
  const [progress, setProgress] = useState<Progress | null>(null);
  const [result, setResult] = useState<string[]>([]);
  const [error, setError] = useState("");
  const n = data.answer.to_check?.length ?? 0;
  if (!n || !data.sources.length) return null;
  const run = async () => {
    setState("running");
    setProgress(null);
    try {
      const flagged = await checkInBrowser(data, setProgress);
      setResult(flagged);
      onFlags(flagged);
      setState("done");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setState("failed");
    }
  };
  const many = n > 1;
  return (
    <div className="model-check" aria-live="polite">
      {(state === "idle" || state === "failed") && (
        <>
          <button type="button" className="second" onClick={run}>
            {state === "failed" ? "Try the check again" : `Check ${many ? `the ${n} cited sentences` : "the cited sentence"} with a model`}
          </button>
          <p className="aside">
            {state === "failed"
              ? `The check did not run: ${error}`
              : "A small language model in your browser reads each sentence against the sections it cites. The first check downloads 96 MB; later ones reuse it."}
          </p>
        </>
      )}
      {state === "running" && (
        <p className="aside">
          {!progress
            ? "Starting the model…"
            : progress.step === "download"
              ? `Downloading the model: ${MB(progress.done)} of ${MB(progress.total)} MB`
              : `Checking: ${progress.done} of ${progress.total} passages read`}
        </p>
      )}
      {state === "done" && (
        <p className="aside">
          {result.length
            ? `The model did not find ${result.length > 1 ? `${result.length} of the sentences` : "one sentence"} in the sections ${result.length > 1 ? "they cite" : "it cites"}, now underlined.`
            : `The model found ${many ? "each sentence" : "the sentence"} in the sections cited. It misses about half of wrong sentences, so read the sections for anything that matters.`}
        </p>
      )}
    </div>
  );
}

export function AnswerView({ data: original, open }: { data: AnswerEvent; open: Open }) {
  const [extra, setExtra] = useState<string[]>([]);
  const unsupported = [...(original.answer.unsupported ?? []), ...extra];
  const data = extra.length ? { ...original, answer: { ...original.answer, unsupported } } : original;
  const v = verdict(data);
  const { citations } = data.answer;
  return (
    <>
      <Prose data={data} open={open} />
      {v && <p className="verdict warn">{v}</p>}
      <ModelCheck data={original} onFlags={setExtra} />
      {citations.length > 0 && (
        <section className="quotes">
          <h3>{data.answer.grounded ? "Quoted from, and checked against the source" : "Quoted from"}</h3>
          <ul>
            {citations.map((c, i) => (
              <li key={i}>
                <button type="button" className="cite" onClick={(e) => open(data, c, e.currentTarget)}>{c.reference}</button>
                <q>{c.quote}</q>
              </li>
            ))}
          </ul>
        </section>
      )}
      <Feedback id={data.message_id} />
    </>
  );
}
