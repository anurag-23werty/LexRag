"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { getJSON } from "@/lib/api";
import { ACTS } from "@/lib/acts";
import type { ActId, Entry, LinkedEntry, Provision as ProvisionData } from "@/lib/types";
import { Statute } from "./Statute";

const cache = new Map<string, ProvisionData>();
const NO_QUOTES: string[] = [];

interface Props {
  act: ActId;
  slug: string;
  quotes?: string[];
  onGo: (slug: string) => void;
  onLoaded?: () => void;
}

function Turn({ to, way, onGo }: { to: Entry | null; way: "Previous" | "Next"; onGo: (slug: string) => void }) {
  if (!to) return <span />;
  return (
    <button type="button" className={`turn ${way.toLowerCase()}`} onClick={() => onGo(to.slug)}>
      <span>{way}</span>
      {to.label}
    </button>
  );
}

/** Sections this one names, or that name it. Long lists (theft is named by dozens) open on request. */
function Links({ title, items, act, onGo }: { title: string; items?: LinkedEntry[]; act: ActId; onGo: (slug: string) => void }) {
  if (!items?.length) return null;
  const list = (
    <ul>
      {items.map((x) => {
        const other = x.act !== act && ACTS.find((a) => a.id === x.act)?.short;
        const text = <><b>{x.label}{other && `, ${other}`}</b>{x.title !== x.label && ` ${x.title}`}</>;
        return (
          <li key={`${x.act}/${x.slug}`}>
            {other ? <Link href={`/acts/?act=${x.act}&at=${x.slug}`}>{text}</Link>
              : <button type="button" onClick={() => onGo(x.slug)}>{text}</button>}
          </li>
        );
      })}
    </ul>
  );
  if (items.length <= 5) return <section className="links"><h3>{title}</h3>{list}</section>;
  return <details className="links"><summary>{title} ({items.length})</summary>{list}</details>;
}

export function Provision({ act, slug, quotes = NO_QUOTES, onGo, onLoaded }: Props) {
  const key = `${act}/${slug}`;
  const [state, setState] = useState<{ key: string; data?: ProvisionData; error?: string }>({ key: "" });
  const [tries, setTries] = useState(0);
  const data = cache.get(key) ?? (state.key === key ? state.data : undefined);
  const error = state.key === key ? state.error : undefined;

  useEffect(() => {
    if (cache.has(key)) return;
    const stop = new AbortController();
    getJSON<ProvisionData>(`/api/acts/${act}/${encodeURIComponent(slug)}`, stop.signal)
      .then((d) => {
        cache.set(key, d);
        setState({ key, data: d });
      })
      .catch((e: Error) => {
        if (!stop.signal.aborted) setState({ key, error: e.message });
      });
    return () => stop.abort();
  }, [act, slug, key, tries]);

  const loaded = !!data;
  useEffect(() => {
    if (loaded) onLoaded?.();
  }, [loaded, key, quotes, onLoaded]);

  if (error)
    return (
      <div className="notice" role="alert">
        <p>This section could not be loaded. {error}</p>
        <button type="button" className="plain" onClick={() => { setState({ key: "" }); setTries(tries + 1); }}>
          Try again
        </button>
      </div>
    );
  if (!data) return <p className="waiting">Opening the section</p>;

  return (
    <article className="provision">
      <header>
        <p className="act">{data.act_title}{data.group && <span>{data.group}</span>}</p>
        <h2>
          {data.label}
          {data.title !== data.label && <span>{data.title}</span>}
        </h2>
      </header>
      <Statute body={data.body} quotes={quotes} />
      <footer>
        {data.note && <p className="aside">{data.note}</p>}
        {data.source_url && (
          <p>
            <a href={`${data.source_url}${data.page ? `#page=${data.page}` : ""}`} target="_blank" rel="noreferrer">
              Check it in the government PDF{data.page ? `, page ${data.page}` : ""}
            </a>
          </p>
        )}
        <Links title="Refers to" items={data.refers_to} act={act} onGo={onGo} />
        <Links title="Referred to by" items={data.referred_by} act={act} onGo={onGo} />
        <nav aria-label="Neighbouring sections">
          <Turn to={data.prev} way="Previous" onGo={onGo} />
          <Turn to={data.next} way="Next" onGo={onGo} />
        </nav>
      </footer>
    </article>
  );
}
