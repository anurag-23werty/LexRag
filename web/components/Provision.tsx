"use client";
import { useEffect, useState } from "react";
import { getJSON } from "@/lib/api";
import type { ActId, Entry, Provision as ProvisionData } from "@/lib/types";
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
        <nav aria-label="Neighbouring sections">
          <Turn to={data.prev} way="Previous" onGo={onGo} />
          <Turn to={data.next} way="Next" onGo={onGo} />
        </nav>
      </footer>
    </article>
  );
}
