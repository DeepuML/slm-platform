"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Eye, GitCompare, Loader2, Moon, Sparkles, Square, Sun, TriangleAlert, Zap } from "lucide-react";
import clsx from "clsx";
import { getJson, postJson, type Example, type GenParams, type ModelId, type ModelInfo, type TaskId } from "@/lib/api";
import { grounding, wordDiff } from "@/lib/analysis";
import { useGeneration } from "@/lib/useGeneration";
import RunPanel, { answerText } from "./RunPanel";

const TASKS: { id: TaskId; label: string; hint: string }[] = [
  { id: "qa", label: "Grounded Q&A", hint: "" },
  { id: "extract", label: "Extraction", hint: "Extract the key figures from the passage as JSON." },
  { id: "summarize", label: "Summarize", hint: "Summarize the passage in one sentence." },
  { id: "rewrite", label: "Plain English", hint: "Rewrite the most important sentence of the passage in plain English." },
  { id: "unanswerable", label: "Unanswerable", hint: "" },
];

const SOURCES: Record<string, string> = { "case-law": "case law", sec: "SEC", "fineweb-edu": "web" };
const DEFAULTS = { temperature: 0, top_p: 1, max_new_tokens: 160, seed: "" };
const CONTEXT = 1024;

export default function Playground() {
  const [passage, setPassage] = useState("");
  const [instruction, setInstruction] = useState("");
  const [task, setTask] = useState<TaskId>("qa");
  const [compare, setCompare] = useState(false);
  const [single, setSingle] = useState<ModelId>("finetuned");
  const [xray, setXray] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [cfg, setCfg] = useState(DEFAULTS);

  const [examples, setExamples] = useState<Example[]>([]);
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [offline, setOffline] = useState(false);
  const [tokens, setTokens] = useState<{ prompt: number; remaining: number } | null>(null);
  const [showSource, setShowSource] = useState<ModelId>("finetuned");

  const base = useGeneration();
  const tuned = useGeneration();
  const startBase = base.start;
  const startTuned = tuned.start;
  const runs = { base, finetuned: tuned };
  const active: ModelId[] = compare ? ["base", "finetuned"] : [single];
  const busy = active.some((m) => runs[m].state.status === "running");

  // ---------- boot: theme, backend status, examples
  useEffect(() => {
    getJson<ModelInfo[]>("/api/models")
      .then(setModels)
      .catch(() => setOffline(true));
    getJson<Example[]>("/api/examples")
      .then((list) => {
        setExamples(list);
        // shareable links: ?ex=<example id>&model=base|finetuned&compare=1&xray=1&run=1
        const q = new URLSearchParams(window.location.search);
        const ex = list.find((e) => e.id === q.get("ex"));
        if (!ex) return;
        setPassage(ex.passage);
        setInstruction(ex.instruction);
        setTask(ex.task);
        if (q.get("model") === "base") setSingle("base");
        if (q.get("compare") === "1") setCompare(true);
        if (q.get("xray") === "1") setXray(true);
        if (q.get("run") === "1") {
          const which: ModelId[] = q.get("compare") === "1" ? ["base", "finetuned"] : [q.get("model") === "base" ? "base" : "finetuned"];
          for (const m of which)
            (m === "base" ? startBase : startTuned)({
              model: m,
              passage: ex.passage,
              instruction: ex.instruction,
              temperature: DEFAULTS.temperature,
              top_p: DEFAULTS.top_p,
              max_new_tokens: DEFAULTS.max_new_tokens,
              seed: null,
            });
        }
      })
      .catch(() => undefined);
  }, [startBase, startTuned]);

  const toggleTheme = () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("theme", next);
    } catch {
      /* private mode */
    }
  };

  // ---------- context meter (debounced, server-side tokenizer; falls back to a rough estimate)
  useEffect(() => {
    if (!passage && !instruction) return;
    const ctl = new AbortController();
    const id = setTimeout(() => {
      postJson<{ prompt_tokens: number; remaining: number }>("/api/count", { passage, instruction }, ctl.signal)
        .then((r) => setTokens({ prompt: r.prompt_tokens, remaining: r.remaining }))
        .catch(() => undefined);
    }, 350);
    return () => {
      clearTimeout(id);
      ctl.abort();
    };
  }, [passage, instruction]);
  const promptTokens = passage || instruction ? (tokens?.prompt ?? Math.round((passage.length + instruction.length) / 4)) : 0;
  const tooLong = promptTokens >= CONTEXT - 8;

  // ---------- actions
  const loadExample = (e: Example) => {
    setPassage(e.passage);
    setInstruction(e.instruction);
    setTask(e.task);
    base.reset();
    tuned.reset();
  };
  const pickTask = (t: (typeof TASKS)[number]) => {
    setTask(t.id);
    if (t.hint && !instruction.trim()) setInstruction(t.hint);
  };

  const generate = useCallback(() => {
    if (!passage.trim() || !instruction.trim() || tooLong) return;
    const seed = cfg.seed.trim() === "" ? null : Number(cfg.seed);
    for (const m of active) {
      const params: GenParams = {
        model: m,
        passage,
        instruction,
        temperature: cfg.temperature,
        top_p: cfg.top_p,
        max_new_tokens: cfg.max_new_tokens,
        seed: Number.isFinite(seed) ? seed : null,
      };
      runs[m].start(params);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [passage, instruction, cfg, compare, single, tooLong]);
  const stopAll = () => active.forEach((m) => runs[m].stop());

  const generateRef = useRef(generate);
  useEffect(() => {
    generateRef.current = generate;
  }, [generate]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        generateRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // ---------- derived views
  const baseText = answerText(base.state);
  const tunedText = answerText(tuned.state);
  const texts = useMemo(() => ({ base: baseText, finetuned: tunedText }), [baseText, tunedText]);
  const diff = useMemo(
    () => (compare && base.state.status === "done" && tuned.state.status === "done" && texts.base && texts.finetuned ? wordDiff(texts.base, texts.finetuned) : null),
    [compare, base.state.status, tuned.state.status, texts.base, texts.finetuned],
  );
  const sourceModel: ModelId = active.includes(showSource) ? showSource : active[0];
  const sourceRanges = useMemo(
    () => (texts[sourceModel] ? grounding(passage, texts[sourceModel]).ranges : []),
    [sourceModel, passage, texts],
  );

  const online = models && !offline;

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 sm:px-6">
      {/* ---------- header */}
      <header className="flex items-center justify-between py-5">
        <div className="flex items-center gap-3">
          <div className="grid h-10 w-10 place-items-center rounded-2xl bg-gradient-to-br from-indigo-500 via-violet-500 to-cyan-400 shadow-[0_8px_30px_-8px_var(--glow)]">
            <Eye size={20} className="text-white" />
          </div>
          <div>
            <h1 className="text-lg font-semibold leading-tight tracking-tight">SLM Lens</h1>
            <p className="text-xs text-muted">125M legal &amp; financial language model</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="chip cursor-default" role="status">
            <span className={clsx("h-2 w-2 rounded-full", online ? "bg-good" : offline ? "bg-bad" : "bg-warn animate-pulse")} />
            {online ? "Model server online" : offline ? "Server offline" : "Connecting…"}
          </span>
          <button className="btn !p-2.5" onClick={toggleTheme} aria-label="Toggle light and dark theme">
            <Sun size={16} className="hidden [[data-theme=dark]_&]:block" />
            <Moon size={16} className="block [[data-theme=dark]_&]:hidden" />
          </button>
        </div>
      </header>

      <section className="py-6 text-center sm:py-10">
        <motion.h2
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          className="gradient-text mx-auto max-w-3xl text-4xl font-semibold tracking-tight sm:text-5xl"
        >
          Watch a small model think, token by token.
        </motion.h2>
        <p className="mx-auto mt-4 max-w-2xl text-balance text-muted">
          Paste a passage, ask a question, and see every word the model writes with how sure it was, what it almost said
          instead, and which parts it copied from your text.
        </p>
      </section>

      {offline && (
        <p role="alert" className="glass mb-6 flex items-start gap-3 p-4 text-sm">
          <TriangleAlert className="mt-0.5 shrink-0 text-warn" size={18} />
          <span>
            Can&apos;t reach the model server. Start it with{" "}
            <code className="rounded bg-line px-1.5 py-0.5 font-mono text-xs">
              backend\.venv\Scripts\python -m uvicorn main:app --port 8000
            </code>
            .
          </span>
        </p>
      )}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        {/* ---------- left: inputs */}
        <section className="glass h-fit p-5 lg:sticky lg:top-6" aria-label="Inputs">
          <div className="mb-4">
            <p className="mb-2 text-xs font-medium uppercase tracking-wider text-muted">Try an example</p>
            <div className="flex flex-wrap gap-2">
              {examples.map((e, i) => {
                const same = examples.filter((x, j) => x.task === e.task && j <= i).length;
                return (
                  <button key={e.id} className="chip" onClick={() => loadExample(e)} title={e.instruction}>
                    <Sparkles size={11} /> {e.label} · {SOURCES[e.source] ?? e.source}
                    {same > 1 ? ` ${same}` : ""}
                  </button>
                );
              })}
              {examples.length === 0 && <span className="text-xs text-muted">Examples load from the server.</span>}
            </div>
          </div>

          <label className="mb-1 flex items-center justify-between text-xs font-medium uppercase tracking-wider text-muted" htmlFor="passage">
            Passage
            <span className={clsx("normal-case tabular-nums", tooLong && "text-bad")}>
              {promptTokens} / {CONTEXT} tokens
            </span>
          </label>
          <textarea
            id="passage"
            className="field min-h-48 resize-y"
            placeholder="Paste a contract clause, filing excerpt or court opinion…"
            value={passage}
            onChange={(e) => setPassage(e.target.value)}
          />
          <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-line" aria-hidden>
            <div
              className={clsx("h-full rounded-full transition-all", tooLong ? "bg-bad" : "bg-gradient-to-r from-indigo-500 to-cyan-400")}
              style={{ width: `${Math.min(100, (promptTokens / CONTEXT) * 100)}%` }}
            />
          </div>
          {tooLong && <p className="mt-1 text-xs text-bad">Too long for the model&apos;s 1,024-token context. Shorten the passage.</p>}

          <p className="mb-2 mt-5 text-xs font-medium uppercase tracking-wider text-muted">Task</p>
          <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Task type">
            {TASKS.map((t) => (
              <button key={t.id} role="radio" aria-checked={task === t.id} className="chip" data-active={task === t.id} onClick={() => pickTask(t)}>
                {t.label}
              </button>
            ))}
          </div>

          <label className="mb-1 mt-5 block text-xs font-medium uppercase tracking-wider text-muted" htmlFor="q">
            Question or instruction
          </label>
          <textarea
            id="q"
            className="field min-h-20 resize-y"
            placeholder="e.g. What was the purchase price?"
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
          />

          {/* mode */}
          <div className="mt-5 flex flex-wrap items-center gap-2">
            <button className="chip" data-active={compare} onClick={() => setCompare((v) => !v)} aria-pressed={compare}>
              <GitCompare size={12} /> Compare base vs fine-tuned
            </button>
            {!compare && (
              <select
                className="chip bg-transparent"
                value={single}
                onChange={(e) => setSingle(e.target.value as ModelId)}
                aria-label="Model"
              >
                <option value="finetuned">Fine-tuned</option>
                <option value="base">Base</option>
              </select>
            )}
            <button className="chip" data-active={xray} onClick={() => setXray((v) => !v)} aria-pressed={xray}>
              <Zap size={12} /> X-ray
            </button>
            <button className="chip ml-auto" onClick={() => setShowSettings((v) => !v)} aria-expanded={showSettings}>
              Settings
            </button>
          </div>

          <AnimatePresence initial={false}>
            {showSettings && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                className="overflow-hidden"
              >
                <div className="mt-3 grid gap-4 rounded-xl border border-line p-4 text-xs sm:grid-cols-2">
                  <Slider label="Temperature" hint={cfg.temperature === 0 ? "0 = greedy, most likely token" : "higher = more varied"} min={0} max={1.5} step={0.05} value={cfg.temperature} onChange={(v) => setCfg({ ...cfg, temperature: v })} />
                  <Slider label="Top-p" hint="sample only from the top probability mass" min={0.1} max={1} step={0.05} value={cfg.top_p} onChange={(v) => setCfg({ ...cfg, top_p: v })} />
                  <Slider label="Max new tokens" hint="capped to fit the 1,024 context" min={16} max={512} step={16} value={cfg.max_new_tokens} onChange={(v) => setCfg({ ...cfg, max_new_tokens: v })} />
                  <label className="block">
                    <span className="mb-1 block font-medium">Seed (optional)</span>
                    <input className="field !py-1.5" inputMode="numeric" placeholder="random" value={cfg.seed} onChange={(e) => setCfg({ ...cfg, seed: e.target.value.replace(/[^0-9]/g, "") })} />
                  </label>
                  <button className="chip w-fit" onClick={() => setCfg(DEFAULTS)}>Reset</button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          <div className="mt-5 flex items-center gap-3">
            {busy ? (
              <button className="btn flex-1" onClick={stopAll}>
                <Square size={14} fill="currentColor" /> Stop
              </button>
            ) : (
              <button className="btn btn-primary flex-1" onClick={generate} disabled={!passage.trim() || !instruction.trim() || tooLong || offline}>
                {busy ? <Loader2 className="animate-spin" size={16} /> : <Sparkles size={16} />} Generate
              </button>
            )}
            <kbd className="hidden rounded-lg border border-line px-2 py-1 text-[11px] text-muted sm:block">Ctrl ⏎</kbd>
          </div>
        </section>

        {/* ---------- right: results */}
        <div className="space-y-6" aria-live="polite">
          <div className={clsx("grid gap-6", compare && "xl:grid-cols-2")}>
            <AnimatePresence mode="popLayout">
              {active.map((m) => (
                <RunPanel key={m} model={m} state={runs[m].state} passage={passage} xray={xray} onStop={runs[m].stop} />
              ))}
            </AnimatePresence>
          </div>

          {diff && (
            <motion.section initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="glass p-5" aria-label="Word-level difference">
              <h3 className="mb-3 text-sm font-semibold">What changed after fine-tuning</h3>
              <p className="text-[0.95rem] leading-7">
                {diff.map((d, i) => (
                  <span
                    key={i}
                    className={clsx(
                      d.type === "del" && "rounded bg-bad/15 px-0.5 text-bad line-through decoration-1",
                      d.type === "add" && "rounded bg-good/15 px-0.5 text-good",
                    )}
                  >
                    {d.text}{" "}
                  </span>
                ))}
              </p>
              <p className="mt-3 text-xs text-muted">
                <span className="text-bad">Red</span> = only in the base answer, <span className="text-good">green</span> = only in the fine-tuned answer.
              </p>
            </motion.section>
          )}

          {passage && active.some((m) => texts[m]) && (
            <section className="glass p-5" aria-label="Source passage with reused text highlighted">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold">Where the answer came from</h3>
                <div className="flex gap-2">
                  {active.map((m) => (
                    <button key={m} className="chip" data-active={sourceModel === m} onClick={() => setShowSource(m)}>
                      Highlight {m === "base" ? "base" : "fine-tuned"}
                    </button>
                  ))}
                </div>
              </div>
              <PassageHighlight passage={passage} ranges={sourceRanges} />
            </section>
          )}
        </div>
      </div>

      <footer className="mt-14 border-t border-line pt-6 text-center text-xs text-muted">
        Research demo, not legal or financial advice. A 125M-parameter model writes fluent text that can be wrong,
        especially names and numbers. Always check answers against the source. Passages are processed in memory and are not stored.
      </footer>
    </div>
  );
}

function PassageHighlight({ passage, ranges }: { passage: string; ranges: [number, number][] }) {
  const parts: React.ReactNode[] = [];
  let last = 0;
  ranges.forEach(([s, e], i) => {
    if (s > last) parts.push(passage.slice(last, s));
    parts.push(<mark key={i} className="src">{passage.slice(s, e)}</mark>);
    last = e;
  });
  parts.push(passage.slice(last));
  return <p className="max-h-72 overflow-auto whitespace-pre-wrap text-sm leading-7 text-muted">{parts}</p>;
}

function Slider(p: { label: string; hint: string; min: number; max: number; step: number; value: number; onChange: (v: number) => void }) {
  return (
    <label className="block">
      <span className="mb-1 flex justify-between font-medium">
        {p.label}
        <span className="tabular-nums text-accent">{p.value}</span>
      </span>
      <input type="range" className="w-full accent-[var(--accent)]" min={p.min} max={p.max} step={p.step} value={p.value} onChange={(e) => p.onChange(Number(e.target.value))} />
      <span className="text-muted">{p.hint}</span>
    </label>
  );
}
