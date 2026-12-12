import type { TokenEvent } from "@/lib/api";
import { LOW_PROB } from "@/lib/analysis";

/** Sparkline of the model's probability for each token it picked. Dips = hesitation. */
export default function ConfidenceStrip({ tokens }: { tokens: TokenEvent[] }) {
  if (tokens.length < 2) return null;
  const W = Math.max(tokens.length - 1, 1);
  const H = 36;
  const y = (p: number) => H - 2 - p * (H - 4);
  const pts = tokens.map((t, i) => `${i},${y(t.prob).toFixed(2)}`).join(" ");
  const low = tokens.filter((t) => t.prob < LOW_PROB);
  return (
    <figure className="mt-3">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className="h-12 w-full overflow-visible"
        role="img"
        aria-label={`Confidence per token. ${low.length} of ${tokens.length} tokens were below 30 percent.`}
      >
        <defs>
          <linearGradient id="cs-fill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.4" />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
          </linearGradient>
        </defs>
        <line x1="0" x2={W} y1={y(LOW_PROB)} y2={y(LOW_PROB)} stroke="var(--line)" strokeDasharray="2 3" vectorEffect="non-scaling-stroke" />
        <polygon points={`0,${H} ${pts} ${W},${H}`} fill="url(#cs-fill)" />
        <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth="1.6" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
        {tokens.map((t, i) =>
          t.prob < LOW_PROB ? (
            <circle key={t.i} cx={i} cy={y(t.prob)} r="2.6" fill="var(--warn)" vectorEffect="non-scaling-stroke" />
          ) : null,
        )}
      </svg>
      <figcaption className="mt-1 flex justify-between text-[11px] text-muted">
        <span>Confidence per token</span>
        <span>{low.length} hesitation{low.length === 1 ? "" : "s"} (&lt;30%)</span>
      </figcaption>
    </figure>
  );
}
