import { Fragment, useMemo, type ReactNode } from "react";
import { findQuotes, parseBody, type Range } from "@/lib/statute";

/** Keeps a closing dash with the word before it, so "unless—" never leaves the dash alone on a line. */
const tidy = (text: string): ReactNode[] =>
  text.split(/(\S+—)/).map((s, i) => (i % 2 ? <span key={i} className="keep">{s}</span> : s));

function marked(text: string, start: number, ranges: Range[]): ReactNode[] {
  const out: ReactNode[] = [];
  let at = 0;
  for (const [a, b] of ranges) {
    const from = Math.max(a - start, at);
    const to = Math.min(b - start, text.length);
    if (to <= from) continue;
    if (from > at) out.push(...tidy(text.slice(at, from)).map((n, i) => <Fragment key={`${at}-${i}`}>{n}</Fragment>));
    out.push(<mark key={from}>{tidy(text.slice(from, to))}</mark>);
    at = to;
  }
  out.push(...tidy(text.slice(at)).map((n, i) => <Fragment key={`${at}-${i}`}>{n}</Fragment>));
  return out;
}

/** The text of a section, clause numbers hung in the margin, with quoted words highlighted. */
export function Statute({ body, quotes = [] }: { body: string; quotes?: string[] }) {
  const blocks = useMemo(() => parseBody(body), [body]);
  const ranges = useMemo(() => findQuotes(body, quotes), [body, quotes]);
  return (
    <div className="statute">
      {blocks.map((b) => (
        <p key={b.start} className={`l${b.level} ${b.kind}`}>
          {b.marker && <span className="num">{b.marker} </span>}
          <span>{marked(b.text, b.start, ranges)}</span>
        </p>
      ))}
    </div>
  );
}
