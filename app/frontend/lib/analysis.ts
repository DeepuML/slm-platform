/** Pure helpers for the visualization: colors, source grounding, number checks, diff. */

/** Probability -> hue (0 = red, 140 = green). Color is never the only signal: low tokens are also underlined. */
export function probHue(p: number): number {
  const c = Math.max(0, Math.min(1, p));
  return Math.round(Math.pow(c, 0.7) * 140);
}
export function tokenColors(p: number) {
  const h = probHue(p);
  return {
    backgroundColor: `hsl(${h} 75% 50% / 0.17)`,
    boxShadow: `inset 0 -2px 0 hsl(${h} 75% 50% / 0.75)`,
  };
}
export const LOW_PROB = 0.3;

// ------------------------------------------------------------------ grounding
interface Word {
  norm: string;
  start: number;
  end: number;
}
const WORD_RE = /[A-Za-z0-9$%][A-Za-z0-9$%.,'’\-/]*/g;

function words(text: string): Word[] {
  const out: Word[] = [];
  for (const m of text.matchAll(WORD_RE)) {
    const start = m.index ?? 0;
    out.push({
      norm: m[0].toLowerCase().replace(/[.,;:]+$/, ""),
      start,
      end: start + m[0].length,
    });
  }
  return out;
}

export interface Grounding {
  ranges: [number, number][]; // character ranges in the passage that the answer reuses
  coverage: number; // share of answer words that sit inside a reused phrase (0..1)
}

/** Passage spans reused by the answer: any run of >= minN consecutive words that appears in both. */
export function grounding(passage: string, answer: string, minN = 3): Grounding {
  const pw = words(passage);
  const aw = words(answer);
  if (aw.length < minN || pw.length < minN) return { ranges: [], coverage: 0 };
  const index = new Map<string, number[]>();
  for (let i = 0; i + minN <= pw.length; i++) {
    const key = pw.slice(i, i + minN).map((w) => w.norm).join(" ");
    const arr = index.get(key);
    if (arr) arr.push(i);
    else index.set(key, [i]);
  }
  const covered = new Array<boolean>(pw.length).fill(false);
  const answerCovered = new Array<boolean>(aw.length).fill(false);
  for (let i = 0; i + minN <= aw.length; i++) {
    const key = aw.slice(i, i + minN).map((w) => w.norm).join(" ");
    const hits = index.get(key);
    if (!hits) continue;
    for (let k = 0; k < minN; k++) answerCovered[i + k] = true;
    for (const j of hits) for (let k = 0; k < minN; k++) covered[j + k] = true;
  }
  const ranges: [number, number][] = [];
  let s = -1;
  for (let j = 0; j <= pw.length; j++) {
    if (j < pw.length && covered[j]) {
      if (s < 0) s = j;
    } else if (s >= 0) {
      ranges.push([pw[s].start, pw[j - 1].end]);
      s = -1;
    }
  }
  return { ranges, coverage: answerCovered.filter(Boolean).length / aw.length };
}

// ------------------------------------------------------------------ fact checks
const NUM_RE = /\$?\d[\d,]*(?:\.\d+)?%?/g;
const normNum = (s: string) => s.replace(/[$,%]/g, "").replace(/\.$/, "");

/** Numbers in the answer that never appear in the passage (a cheap hallucination hint, not proof). */
export function unfoundNumbers(passage: string, answer: string): string[] {
  const hay = passage.replace(/,/g, "");
  const out = new Set<string>();
  for (const m of answer.matchAll(NUM_RE)) {
    const n = normNum(m[0]);
    if (n.length >= 2 && !hay.includes(n)) out.add(m[0].replace(/[.,]+$/, ""));
  }
  return [...out];
}

const DECLINE_RE =
  /(does not|doesn't|do not|not)\s+(explicitly\s+)?(state|provide|mention|specify|say|contain|include|address|indicate|describe|discuss|identify|report|disclose|give)|no information|not (stated|mentioned|specified|provided)/i;
export const isDecline = (answer: string) => DECLINE_RE.test(answer);

// ------------------------------------------------------------------ diff
export interface DiffOp {
  type: "same" | "del" | "add";
  text: string;
}
/** Word-level diff (LCS). Fine for answers of a few hundred words. */
export function wordDiff(a: string, b: string): DiffOp[] {
  const x = a.split(/\s+/).filter(Boolean);
  const y = b.split(/\s+/).filter(Boolean);
  const n = x.length;
  const m = y.length;
  const dp: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      dp[i][j] = x[i] === y[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const ops: DiffOp[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (x[i] === y[j]) {
      ops.push({ type: "same", text: x[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) ops.push({ type: "del", text: x[i++] });
    else ops.push({ type: "add", text: y[j++] });
  }
  while (i < n) ops.push({ type: "del", text: x[i++] });
  while (j < m) ops.push({ type: "add", text: y[j++] });
  return ops;
}
