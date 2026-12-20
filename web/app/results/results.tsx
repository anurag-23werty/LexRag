"use client";
import { useEffect, useRef, useState } from "react";
import { getJSON } from "@/lib/api";
import { ACTS } from "@/lib/acts";
import type { Ladder, LadderRow, Run, RunResult } from "@/lib/types";

type Mode = "retrieval" | "full";
const VIEWS: Record<Mode, { name: string; url: string; about: string; metrics: [key: string, label: string, term: string][] }> = {
  retrieval: {
    name: "Finding the right section",
    url: "/api/eval/ladder?mode=retrieval",
    about: "Did the search bring back the sections a correct answer needs?",
    metrics: [
      ["recall@5", "Needed sections in the top five", "Recall@5"],
      ["hit@1", "First result is right", "Hit@1"],
      ["mrr", "How high the first right result ranks", "MRR"],
    ],
  },
  full: {
    name: "Answering correctly",
    url: "/api/eval/ladder?mode=full&split=dev",
    about: "Did it answer when it should, refuse when it should, and stick to the law? A second AI model from a different company marks the answers.",
    metrics: [
      ["correctness", "Answer is correct", "Correctness"],
      ["faithfulness", "Sticks to the quoted law", "Faithfulness"],
      ["correct_decision", "Answers or refuses rightly", "Decision accuracy"],
    ],
  },
};
const NAMES: Record<string, string> = {
  baseline: "Plain vector search",
  step0_grounded: "Quotes checked against the source",
  step1_structure: "One passage per section",
  step2_hybrid: "Keyword search added",
  step3_rerank: "Reranker added",
  step4_contextual: "Act and chapter added to passages",
  step5_parent_child: "Match a clause, read the whole section",
  step6_reorder: "Best passages placed first and last",
  step7_multi_query: "Question asked three ways",
  step8_decompose: "Long questions split up",
  step9_router: "Act chosen before searching",
  step10_crag: "Weak results searched again",
  full: "Everything switched on",
  production: "Method used on this site",
  side_cohere_pro: "Cohere reranker, used on this site",
  side_dense_only: "Vector search only",
  side_sparse_only: "Keyword search only",
  side_tinybert: "Smaller reranker",
  side_rerank10: "Reranking 10 passages",
  side_rerank15: "Reranking 15 passages",
  side_rerank20: "Reranking 20 passages",
};
const TYPES: Record<string, string> = { unanswerable: "Not covered by the acts" };
// The site reranks with Cohere; production runs from before that switch must not be shown as the live version.
const isLive = (r: LadderRow) => r.pipeline === "side_cohere_pro" || (r.pipeline === "production" && !!r.description?.includes("Cohere"));
const nameOf = (r: LadderRow) => (r.pipeline === "production" && !isLive(r) ? "This site’s method, with its earlier reranker" : (NAMES[r.pipeline] ?? r.pipeline));

const pct = (v: number | null | undefined) => (v == null ? "–" : (v * 100).toFixed(1));
const typeName = (t: string) => TYPES[t] ?? (t.charAt(0).toUpperCase() + t.slice(1)).replaceAll("_", " ");
const refName = (ref: string) => {
  const [act, slug = ""] = ref.split("/");
  const text = slug.replace("-", " ").replace(/ (\d+)([a-z]+)$/, (_, n: string, l: string) => ` ${n}${l.toUpperCase()}`);
  return `${ACTS.find((a) => a.id === act)?.short ?? act} ${text}`;
};
const missed = (r: RunResult, mode: string) =>
  mode === "retrieval" ? r.qtype !== "unanswerable" && (r.metrics?.["recall@5"] ?? 1) < 1 : r.metrics?.correct_decision === 0 || (r.metrics?.correctness ?? 1) < 0.75;

function Table({ rows, mode, open, current, caption }: { rows: LadderRow[]; mode: Mode; open: (r: LadderRow) => void; current?: number; caption: string }) {
  const { metrics } = VIEWS[mode];
  const main = metrics[0]![0];
  const n = new Set(rows.map((r) => r.overall.n));
  return (
    <div className="scroll">
      <table className="ladder">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Version</th>
            <td className="bar" />
            {metrics.map(([k, label, term]) => (
              <th key={k} scope="col">{label} <span>({term})</span></th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.run_id} className={isLive(r) ? "live" : undefined}>
              <th scope="row">
                <button type="button" aria-expanded={current === r.run_id} onClick={() => open(r)}>{nameOf(r)}</button>
                {n.size > 1 && <span>{r.overall.n} questions</span>}
              </th>
              <td className="bar" aria-hidden="true"><span style={{ width: `${(r.overall[main] ?? 0) * 100}%` }} /></td>
              {metrics.map(([k]) => <td key={k}>{pct(r.overall[k])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Question({ r, mode }: { r: RunResult; mode: string }) {
  const needed = new Set(r.relevant_refs ?? []);
  const found = (r.retrieved_refs ?? []).slice(0, 5).map((x) => x.split(";"));
  return (
    <details className="question">
      <summary>
        <span>{r.question}</span>
        <span className={missed(r, mode) ? "bad" : undefined}>{missed(r, mode) ? "Missed" : "Passed"}</span>
      </summary>
      <dl>
        <dt>Needs</dt>
        <dd>{needed.size ? [...needed].map(refName).join(", ") : "Nothing. The acts don’t cover this, so it should refuse."}</dd>
        <dt>Found</dt>
        <dd>
          {found.length ? (
            <ol>{found.map((refs, i) => <li key={i} className={refs.some((x) => needed.has(x)) ? "hit" : undefined}>{refs.filter(Boolean).map(refName).join(", ") || "Passage without a section number"}</li>)}</ol>
          ) : "Nothing"}
        </dd>
        {r.answer?.answer && <><dt>Answer given</dt><dd>{r.answer.answer}</dd></>}
        {r.reference_answer && <><dt>Expected</dt><dd>{r.reference_answer}</dd></>}
        {r.answer?.judge?.rationale && <><dt>Marker’s note</dt><dd>{r.answer.judge.correctness} out of 5. {r.answer.judge.rationale}</dd></>}
      </dl>
    </details>
  );
}

function Detail({ row, close }: { row: LadderRow; close: () => void }) {
  const [run, setRun] = useState<Run | null>(null);
  const [error, setError] = useState("");
  const [type, setType] = useState("");
  const [only, setOnly] = useState(true);
  const top = useRef<HTMLElement>(null);
  useEffect(() => {
    const stop = new AbortController();
    getJSON<Run>(`/api/eval/runs/${row.run_id}`, stop.signal).then(setRun).catch((e: Error) => !stop.signal.aborted && setError(e.message));
    top.current?.scrollIntoView({ block: "start" });
    return () => stop.abort();
  }, [row.run_id]);
  const mode = run?.run.mode ?? "";
  const shown = run?.results.filter((r) => (!type || r.qtype === type) && (!only || missed(r, mode))) ?? [];
  return (
    <section className="detail" ref={top}>
      <h2>{nameOf(row)}: question by question</h2>
      {error && <p className="notice" role="alert">The questions could not be loaded. {error}</p>}
      {!run && !error && <p className="waiting">Loading the questions</p>}
      {run && (
        <>
          <div className="options">
            <label>
              Type
              <select value={type} onChange={(e) => setType(e.target.value)}>
                <option value="">All types</option>
                {[...new Set(run.results.map((r) => r.qtype))].sort().map((t) => <option key={t} value={t}>{typeName(t)}</option>)}
              </select>
            </label>
            <label><input type="checkbox" checked={only} onChange={(e) => setOnly(e.target.checked)} /> Only the ones it missed</label>
            <span>{shown.length} of {run.results.length} questions</span>
            <button type="button" className="plain" onClick={close}>Close</button>
          </div>
          {shown.length ? shown.map((r) => <Question key={r.qid} r={r} mode={mode} />) : <p>No questions match. {only && "It missed none of these."}</p>}
        </>
      )}
    </section>
  );
}

export function Results() {
  const [mode, setMode] = useState<Mode>("retrieval");
  const [ladder, setLadder] = useState<Ladder | null>(null);
  const [error, setError] = useState("");
  const [row, setRow] = useState<LadderRow | null>(null);
  const [judged, setJudged] = useState<boolean | null>(null);

  useEffect(() => {
    const stop = new AbortController();
    setLadder(null);
    setRow(null);
    setError("");
    getJSON<Ladder>(VIEWS[mode].url, stop.signal).then(setLadder).catch((e: Error) => !stop.signal.aborted && setError(e.message));
    return () => stop.abort();
  }, [mode]);
  useEffect(() => {
    getJSON<{ metrics: object }>("/api/eval/calibration").then((c) => setJudged(Object.keys(c.metrics).length > 0)).catch(() => {});
  }, []);

  const steps = ladder?.rows.filter((r) => !r.pipeline.startsWith("side_")) ?? [];
  const sides = ladder?.rows.filter((r) => r.pipeline.startsWith("side_")) ?? [];
  const live = sides.find((r) => isLive(r)) ?? steps.find((r) => isLive(r));
  const first = steps.find((r) => r.pipeline === "baseline");
  const n = (ladder?.rows ?? []).reduce((m, r) => Math.max(m, (mode === "retrieval" ? r.overall.n_answerable : r.overall.n) ?? 0), 0);
  return (
    <main id="main" className="sheet wide">
      <h1>Test results</h1>
      <p>LexRAG was built one change at a time, and each version sat the same test on the four acts. Open a version to see the questions it got wrong.</p>
      <div className="tabs" role="group" aria-label="Which test">
        {(Object.keys(VIEWS) as Mode[]).map((m) => (
          <button key={m} type="button" aria-pressed={m === mode} onClick={() => setMode(m)}>{VIEWS[m].name}</button>
        ))}
      </div>
      <p>
        {VIEWS[mode].about}
        {n > 0 && ` Scores are out of 100, over ${n} questions.`}
        {mode === "full" && judged === false && " Its marking has not yet been compared with a person’s, so read small differences with care."}
      </p>
      {error && <p className="notice" role="alert">The results could not be loaded. {error}</p>}
      {!ladder && !error && <p className="waiting">Loading the results</p>}
      {ladder && !ladder.rows.length && <p>No test has been run here yet.</p>}
      {live && (
        <p className="found">
          The version running on this site scores {pct(live.overall[VIEWS[mode].metrics[0]![0]])} for “{VIEWS[mode].metrics[0]![1].toLowerCase()}”
          {first && first !== live && `, up from ${pct(first.overall[VIEWS[mode].metrics[0]![0]])} for the first one`}.
        </p>
      )}
      {steps.length > 0 && <Table rows={steps} mode={mode} open={setRow} current={row?.run_id} caption="Each version keeps the changes above it" />}
      {sides.length > 0 && <Table rows={sides} mode={mode} open={setRow} current={row?.run_id} caption="Other settings tried" />}
      {row && <Detail key={row.run_id} row={row} close={() => setRow(null)} />}
    </main>
  );
}
