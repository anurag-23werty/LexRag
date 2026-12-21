"use client";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { Provision } from "@/components/Provision";
import { ACTS, isAct } from "@/lib/acts";
import { getJSON } from "@/lib/api";
import type { ActId, Contents } from "@/lib/types";

const href = (act: ActId, slug?: string) => `/acts/?act=${act}${slug ? `&at=${slug}` : ""}`;

export function Reader() {
  const params = useSearchParams();
  const router = useRouter();
  const wanted = params.get("act");
  const act: ActId = isAct(wanted) ? wanted : "constitution";
  const at = params.get("at");
  const [toc, setToc] = useState<Contents | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const needle = useDeferredValue(filter).trim().toLowerCase();
  const list = useRef<HTMLElement>(null);

  useEffect(() => {
    const stop = new AbortController();
    setError("");
    getJSON<Contents>(`/api/acts/${act}`, stop.signal).then(setToc).catch((e: Error) => !stop.signal.aborted && setError(e.message));
    return () => stop.abort();
  }, [act]);

  const groups = useMemo(() => {
    if (toc?.act !== act) return [];
    const number = /^\d+[a-z]*$/.test(needle);
    const out: { name: string; items: Contents["items"] }[] = [];
    for (const it of toc.items) {
      const hit = !needle || (number ? it.label.toLowerCase().split(" ")[1]?.startsWith(needle) : `${it.label} ${it.title} ${it.group}`.toLowerCase().includes(needle));
      if (!hit) continue;
      const g = out.at(-1);
      if (g?.name === it.group) g.items.push(it);
      else out.push({ name: it.group, items: [it] });
    }
    return out;
  }, [toc, act, needle]);

  // keep the open section visible in the contents list without moving the page
  useEffect(() => {
    const box = list.current;
    const now = box?.querySelector<HTMLElement>("[aria-current=page]");
    if (!box || !now) return;
    const top = now.getBoundingClientRect().top - box.getBoundingClientRect().top;
    if (top < 60 || top > box.clientHeight - 60) box.scrollTop += top - box.clientHeight / 3;
  }, [at, groups]);

  useEffect(() => {
    if (at) window.scrollTo({ top: 0 });
  }, [at, act]);

  const info = ACTS.find((a) => a.id === act)!;
  return (
    <div className={at ? "reader reading" : "reader"}>
      <div className="contents">
        <div className="pick">
          <h1>Read the acts</h1>
          <nav aria-label="Acts" className="acts">
            {ACTS.map((a) => (
              <Link key={a.id} href={href(a.id)} aria-current={a.id === act ? "true" : undefined} onClick={() => setFilter("")}>
                {a.short}
              </Link>
            ))}
          </nav>
          <p>{info.name}. {info.about}.</p>
          <label>
            Find by number or words
            <input type="search" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder={act === "constitution" ? "21 or equality" : act === "bsa" ? "63 or witness" : act === "bns" ? "303 or theft" : "35 or bail"} />
          </label>
        </div>
        <nav aria-label="Contents" className="list" ref={list}>
          {error && <p className="notice" role="alert">The contents could not be loaded. {error}</p>}
          {!error && toc?.act !== act && <p className="waiting">Loading the contents</p>}
          {toc?.act === act && !groups.length && <p>Nothing in this act matches “{filter}”. Try another word, or another act above.</p>}
          {groups.map((g) => (
            <section key={`${g.name}${g.items[0]?.slug}`}>
              {g.name && <h2>{g.name}</h2>}
              <ul>
                {g.items.map((it) => (
                  <li key={it.slug}>
                    <Link href={href(act, it.slug)} prefetch={false} scroll={false} aria-current={it.slug === at ? "page" : undefined}>
                      <span>{it.label.replace(/^(Section|Article|First Schedule entry for) /, "")}</span>
                      {it.title !== it.label && <span>{it.title}</span>}
                    </Link>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </nav>
      </div>
      <main id="main" className="page">
        {at ? (
          <>
            <Link className="back" href={href(act)}>Contents of the {info.short}</Link>
            <Provision act={act} slug={at} onGo={(slug) => router.push(href(act, slug), { scroll: false })} />
          </>
        ) : (
          <p className="waiting">Choose a section from the contents to read it here.</p>
        )}
      </main>
    </div>
  );
}
