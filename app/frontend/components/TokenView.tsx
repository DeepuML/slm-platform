"use client";

import { useState } from "react";
import type { Top5, TokenEvent } from "@/lib/api";
import { LOW_PROB, tokenColors } from "@/lib/analysis";

const pct = (p: number) => `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
const show = (t: string) => (t.trim() === "" ? JSON.stringify(t) : t);

/** Every generated token as a chip tinted by the model's probability for it. Hover or focus for the top-5. */
export default function TokenView({
  tokens,
  xray,
  running,
}: {
  tokens: TokenEvent[];
  xray: boolean;
  running: boolean;
}) {
  const [active, setActive] = useState<TokenEvent | null>(null);
  const maxEntropy = Math.log(16384);

  return (
    <div>
      <div role="group" aria-label="Generated tokens, colored by probability" className="min-h-16">
        {tokens.map((t) => (
          <span
            key={t.i}
            tabIndex={0}
            data-low={t.prob < LOW_PROB}
            className={`tok ${running && t.i === tokens.length - 1 ? "tok-new" : ""}`}
            style={{
              ...tokenColors(t.prob),
              ...(xray
                ? { borderBottom: `3px solid hsl(${40 - 40 * Math.min(1, t.entropy / (maxEntropy * 0.5))} 90% 55% / ${0.25 + Math.min(0.75, t.entropy / 6)})` }
                : {}),
            }}
            title={`${show(t.text)}  ·  ${pct(t.prob)}`}
            onMouseEnter={() => setActive(t)}
            onFocus={() => setActive(t)}
          >
            {t.text}
          </span>
        ))}
        {running && <span className="ml-1 inline-block h-4 w-2 translate-y-0.5 animate-pulse rounded-sm bg-accent" aria-hidden />}
      </div>
      <Inspector token={active} xray={xray} />
    </div>
  );
}

function Inspector({ token, xray }: { token: TokenEvent | null; xray: boolean }) {
  if (!token)
    return (
      <p className="mt-3 text-xs text-muted">
        Hover or focus a token to see what else the model considered. Dotted underline = under 30% confident.
      </p>
    );
  return (
    <div className="mt-3 rounded-xl border border-line bg-card-solid/60 p-3" aria-live="polite">
      <div className="mb-2 flex items-center justify-between text-xs text-muted">
        <span>
          Token #{token.i + 1}: <b className="font-mono text-fg">{show(token.text)}</b>
        </span>
        <span>
          {pct(token.prob)} chosen{xray ? ` · entropy ${token.entropy.toFixed(2)} nats` : ""}
        </span>
      </div>
      <ul className="space-y-1">
        {token.top5.map((a: Top5) => {
          const chosen = a.id === token.id;
          return (
            <li key={a.id} className="flex items-center gap-2 text-xs">
              <span className="w-24 shrink-0 truncate font-mono" title={a.token}>
                {show(a.token)}
              </span>
              <span className="h-2 flex-1 overflow-hidden rounded-full bg-line">
                <span
                  className="block h-full rounded-full"
                  style={{
                    width: `${Math.max(2, a.prob * 100)}%`,
                    background: chosen ? "linear-gradient(90deg,#6366f1,#22d3ee)" : "var(--muted)",
                    opacity: chosen ? 1 : 0.5,
                  }}
                />
              </span>
              <span className="w-12 shrink-0 text-right tabular-nums text-muted">{pct(a.prob)}</span>
              {chosen && <span className="text-[10px] font-semibold text-accent-2">picked</span>}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
