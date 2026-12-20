export interface Block {
  start: number; // offset of `text` in the provision body
  text: string;
  marker: string | null; // "(1)", "(a)", "Provided"
  level: 0 | 1 | 2 | 3;
  kind: "clause" | "note" | "heading";
}

const ROMAN = /^[ivxl]+$/;

/** Split a provision into clauses so they can hang in the margin the way printed statutes set them. */
export function parseBody(body: string): Block[] {
  const blocks: Block[] = [];
  let offset = 0;
  let lastLetter = "";
  for (const line of body.split("\n")) {
    const start = offset;
    offset += line.length + 1;
    if (!line.trim()) continue;
    if (/^(Illustrations?|Explanations?|Exceptions?)\.?$/.test(line.trim())) {
      blocks.push({ start, text: line, marker: null, level: 0, kind: "heading" });
      lastLetter = "";
      continue;
    }
    const m = /^(\((\w{1,4})\))\s*/.exec(line);
    if (m?.[1] && m[2]) {
      const id = m[2];
      let level: Block["level"] = 1;
      if (/^\d/.test(id)) lastLetter = "";
      else if (/^[A-Z]/.test(id)) level = 3;
      // "(i)" is a letter after "(h)" and a numeral otherwise
      else if (ROMAN.test(id) && !(id.length === 1 && lastLetter && id.charCodeAt(0) === lastLetter.charCodeAt(0) + 1)) level = 3;
      else {
        level = 2;
        lastLetter = id;
      }
      blocks.push({ start: start + m[0].length, text: line.slice(m[0].length), marker: m[1], level, kind: "clause" });
      continue;
    }
    const note = /^(Provided|Explanation|Exception|Illustration)/.test(line);
    blocks.push({ start, text: line, marker: null, level: note ? 1 : 0, kind: note ? "note" : "clause" });
  }
  return blocks;
}

export type Range = [number, number];

/** Where a quote sits in the text, ignoring differences in spacing and punctuation. Ellipses split a quote. */
export function findQuotes(body: string, quotes: string[]): Range[] {
  const found: Range[] = [];
  for (const piece of quotes.flatMap((q) => q.split(/\.\.\.|…/))) {
    const words = piece.match(/[\p{L}\p{N}]+/gu) ?? [];
    if (words.length < 3) continue;
    const m = new RegExp(words.join("[^\\p{L}\\p{N}]{1,8}"), "iu").exec(body);
    if (m) found.push([m.index, m.index + m[0].length]);
  }
  found.sort((a, b) => a[0] - b[0]);
  const merged: Range[] = [];
  for (const r of found) {
    const last = merged.at(-1);
    if (last && r[0] <= last[1] + 2) last[1] = Math.max(last[1], r[1]);
    else merged.push([...r]);
  }
  return merged;
}
