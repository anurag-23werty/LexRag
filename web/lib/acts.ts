import type { ActId } from "./types";

export const ACTS: { id: ActId; short: string; name: string; about: string }[] = [
  { id: "constitution", short: "Constitution", name: "Constitution of India", about: "Fundamental rights, Parliament, courts, the states" },
  { id: "bns", short: "BNS", name: "Bharatiya Nyaya Sanhita, 2023", about: "Offences and punishments. Replaced the Indian Penal Code" },
  { id: "bnss", short: "BNSS", name: "Bharatiya Nagarik Suraksha Sanhita, 2023", about: "Arrest, bail, investigation, trial. Replaced the CrPC" },
  { id: "bsa", short: "BSA", name: "Bharatiya Sakshya Adhiniyam, 2023", about: "What counts as evidence. Replaced the Evidence Act" },
];

export const isAct = (s: string | null | undefined): s is ActId => ACTS.some((a) => a.id === s);

/** "bns/section-303" → { act: "bns", slug: "section-303" }; null for uploads. */
export function splitRef(ref: string | null): { act: ActId; slug: string } | null {
  const [act, slug] = (ref ?? "").split("/");
  return isAct(act) && slug ? { act, slug } : null;
}

/** Short form used inside an answer: "Section 303, BNS" → "BNS s. 303", "Article 21, Constitution" → "Art. 21". */
export function shortCite(reference: string): string {
  const row = reference.match(/^First Schedule entry for BNS section (\d+), BNSS$/);
  if (row) return `BNSS Sch. 1, s. ${row[1]}`;
  const m = reference.match(/^(Section|Article) (\S+), (\S+)$/);
  if (!m) return reference.replace(/, Constitution$/, "");
  return m[1] === "Article" ? `Art. ${m[2]}` : `${m[3]} s. ${m[2]}`;
}
