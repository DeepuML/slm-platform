"use client";

import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, Ban, Check, Copy, Gauge, Quote, Square } from "lucide-react";
import clsx from "clsx";
import type { ModelId } from "@/lib/api";
import type { RunState } from "@/lib/useGeneration";
import { grounding, isDecline, unfoundNumbers } from "@/lib/analysis";
import TokenView from "./TokenView";
import ConfidenceStrip from "./ConfidenceStrip";

const NAMES: Record<ModelId, { title: string; sub: string }> = {
  base: { title: "Base model", sub: "pretrained only, no instruction tuning" },
  finetuned: { title: "Fine-tuned model", sub: "trained on 10k grounded Q&A pairs" },
};

export function answerText(s: RunState): string {
  return (s.done?.text ?? s.tokens.map((t) => t.text).join("")).trim();
}

export default function RunPanel({
  model,
  state,
  passage,
  xray,
  onStop,
}: {
  model: ModelId;
  state: RunState;
  passage: string;
  xray: boolean;
  onStop: () => void;
}) {
  const [plain, setPlain] = useState(false);
  const [copied, setCopied] = useState(false);
  const running = state.status === "running";
  const text = answerText(state);

  const analysis = useMemo(() => {
    if (!text) return null;
    const g = grounding(passage, text);
    return { g, missing: unfoundNumbers(passage, text), decline: isDecline(text) };
  }, [passage, text]);

  const meanProb = state.tokens.length ? state.tokens.reduce((a, t) => a + t.prob, 0) / state.tokens.length : 0;
  const elapsed = state.startedAt && state.endedAt ? state.endedAt - state.startedAt : 0;
  const genMs = state.firstTokenAt && state.endedAt ? state.endedAt - state.firstTokenAt : 0;
  const tps = genMs > 0 && state.tokens.length > 1 ? ((state.tokens.length - 1) / genMs) * 1000 : 0;

  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  return (
    <motion.section
      layout
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 8 }}
      transition={{ type: "spring", stiffness: 260, damping: 26 }}
      className="glass flex flex-col p-5"
      aria-label={`${NAMES[model].title} output`}
    >
      <header className="mb-3 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            <span
              className={clsx("h-2.5 w-2.5 rounded-full", model === "finetuned" ? "bg-accent-2" : "bg-accent")}
              aria-hidden
            />
            {NAMES[model].title}
          </h2>
          <p className="text-xs text-muted">{NAMES[model].sub}</p>
        </div>
        <div className="flex gap-2">
          {running && (
            <button className="btn !px-3 !py-1.5 !text-xs" onClick={onStop} aria-label="Stop generating">
              <Square size={12} fill="currentColor" /> Stop
            </button>
          )}
          {text && !running && (
            <>
              <button className="chip" data-active={plain} onClick={() => setPlain((v) => !v)}>
                {plain ? "Plain text" : "Token view"}
              </button>
              <button className="chip" onClick={copy} aria-label="Copy answer">
                {copied ? <Check size={12} /> : <Copy size={12} />} {copied ? "Copied" : "Copy"}
              </button>
            </>
          )}
        </div>
      </header>

      {state.status === "idle" && (
        <p className="py-10 text-center text-sm text-muted">Press Generate to see this model answer.</p>
      )}

      {state.status === "running" && state.tokens.length === 0 && (
        <div className="space-y-2 py-3" aria-label="Waiting for the first token">
          <div className="skeleton h-4 w-11/12" />
          <div className="skeleton h-4 w-9/12" />
          <div className="skeleton h-4 w-10/12" />
        </div>
      )}

      {state.error && (
        <p role="alert" className="rounded-xl border border-bad/40 bg-bad/10 p-3 text-sm text-bad">
          {state.error}
        </p>
      )}

      {state.tokens.length > 0 &&
        (plain && !running ? (
          <p className="whitespace-pre-wrap text-[0.95rem] leading-7">{text}</p>
        ) : (
          <TokenView tokens={state.tokens} xray={xray} running={running} />
        ))}

      {!running && <ConfidenceStrip tokens={state.tokens} />}

      {state.status === "done" && (
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-3 text-xs">
          <StopBadge reason={state.done?.stop_reason} />
          <Stat icon={<Gauge size={12} />} label={`${state.tokens.length} tokens`} />
          {tps > 0 && <Stat label={`${tps.toFixed(0)} tok/s`} />}
          {elapsed ? <Stat label={`${(elapsed / 1000).toFixed(1)}s`} /> : null}
          <Stat label={`avg confidence ${(meanProb * 100).toFixed(0)}%`} />
          {analysis && analysis.g.coverage > 0 && (
            <Stat icon={<Quote size={12} />} label={`${Math.round(analysis.g.coverage * 100)}% copied from passage`} />
          )}
          {analysis?.decline && (
            <span className="inline-flex items-center gap-1 rounded-full bg-accent/15 px-2.5 py-1 font-medium text-accent">
              <Ban size={12} /> Declines to answer
            </span>
          )}
        </div>
      )}

      {analysis && analysis.missing.length > 0 && state.status === "done" && (
        <p className="mt-3 flex items-start gap-2 rounded-xl border border-warn/40 bg-warn/10 p-3 text-xs text-warn" role="status">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          <span>
            Not found in the passage: <b className="font-mono">{analysis.missing.join(", ")}</b>. These numbers may be
            made up. Check them against the source.
          </span>
        </p>
      )}
    </motion.section>
  );
}

function Stat({ label, icon }: { label: string; icon?: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-line px-2.5 py-1 text-muted">
      {icon}
      {label}
    </span>
  );
}

function StopBadge({ reason }: { reason?: string }) {
  const map: Record<string, { text: string; cls: string }> = {
    eos: { text: "Finished cleanly", cls: "bg-good/15 text-good" },
    length: { text: "Hit the length limit", cls: "bg-warn/15 text-warn" },
    cancelled: { text: "Stopped by you", cls: "bg-line text-muted" },
  };
  const m = map[reason ?? "eos"] ?? map.eos;
  return <span className={clsx("rounded-full px-2.5 py-1 font-medium", m.cls)}>{m.text}</span>;
}
