"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  streamGenerate,
  type DoneEvent,
  type EosEvent,
  type GenEvent,
  type GenParams,
  type MetaEvent,
  type TokenEvent,
} from "./api";

export type RunStatus = "idle" | "running" | "done" | "error";

export interface RunState {
  status: RunStatus;
  tokens: TokenEvent[];
  meta?: MetaEvent;
  eos?: EosEvent;
  done?: DoneEvent;
  error?: string;
  startedAt?: number;
  firstTokenAt?: number;
  endedAt?: number;
}

const IDLE: RunState = { status: "idle", tokens: [] };

/** One streaming generation at a time. start() resets, stop() aborts the HTTP stream (the server then stops). */
export function useGeneration() {
  const [state, setState] = useState<RunState>(IDLE);
  const abortRef = useRef<AbortController | null>(null);

  const stop = useCallback(() => abortRef.current?.abort(), []);
  useEffect(() => () => abortRef.current?.abort(), []);

  const start = useCallback(async (params: GenParams) => {
    abortRef.current?.abort();
    const ctl = new AbortController();
    abortRef.current = ctl;
    setState({ status: "running", tokens: [], startedAt: performance.now() });

    const onEvent = (e: GenEvent) => {
      if (abortRef.current !== ctl) return; // a newer run replaced this one: ignore its late events
      setState((s) => {
        switch (e.type) {
          case "meta":
            return { ...s, meta: e };
          case "token":
            return { ...s, tokens: [...s.tokens, e], firstTokenAt: s.firstTokenAt ?? performance.now() };
          case "eos":
            return { ...s, eos: e };
          case "done":
            return { ...s, done: e, status: "done", endedAt: performance.now() };
          case "error":
            return { ...s, status: "error", error: e.message, endedAt: performance.now() };
        }
      });
    };

    try {
      await streamGenerate(params, onEvent, ctl.signal);
      if (abortRef.current !== ctl) return;
      setState((s) => (s.status === "running" ? { ...s, status: "done", endedAt: performance.now() } : s));
    } catch (err) {
      if (abortRef.current !== ctl) return; // superseded by a newer run, not a user Stop
      if (ctl.signal.aborted) {
        // user pressed Stop: keep whatever streamed so far, mark as cancelled
        setState((s) => ({
          ...s,
          status: "done",
          done: s.done ?? { type: "done", stop_reason: "cancelled", n_tokens: s.tokens.length, text: s.tokens.map((t) => t.text).join("").trim() },
          endedAt: performance.now(),
        }));
      } else {
        const msg = err instanceof Error ? err.message : "Request failed";
        setState((s) => ({ ...s, status: "error", error: msg, endedAt: performance.now() }));
      }
    }
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    setState(IDLE);
  }, []);

  return { state, start, stop, reset };
}
