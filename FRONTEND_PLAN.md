# Frontend Plan: SLM Output Visualizer

A modern web app to try the 125M legal/financial model, compare the base and fine-tuned
versions, and see *how* the model produces each answer.

## Facts the design depends on

- Small Llama-style model: 125M params, context **1024 tokens**, vocab 16,384.
- Prompt template: `### Passage:\n{passage}\n\n### Question:\n{instruction}\n\n### Answer:\n`.
  Generation stops at `<|eos|>` (id 1). Prompt + output must fit in 1024 tokens.
- Five task types: grounded QA, extraction, summarize, rewrite, unanswerable.
- Two models to compare: **base** (epoch-11 pretrained) and **fine-tuned** (`sft/run1/best`).
- It writes fluent legal text but can be wrong. The UI must never present output as fact.

## Look and feel (applies to every phase)

- Modern product-site style: generous whitespace, large type, soft gradients, glass-style
  cards, rounded corners, subtle shadows, smooth micro-animations.
- Dark and light themes, system default; one accent color; monospace for tokens.
- Responsive from phone to wide desktop. Accessible: WCAG AA contrast, keyboard navigation,
  color is never the only signal.

## Phase 0: Decisions and setup

- Stack: **Next.js + TypeScript + Tailwind + shadcn/ui**, Framer Motion (animation),
  Recharts or visx (charts).
- Backend: small **FastAPI** service that loads the model and streams tokens (SSE).
- Design tokens (colors, type scale, spacing), theme switch, empty styled app shell.
- **Done when:** the app runs locally and shows the styled shell.

## Phase 1: Core playground

- Passage box, question box, task-type selector (fills the right template).
- Generate with **streaming tokens** and a stop button.
- Settings drawer: temperature, top-p, max new tokens (capped to fit 1024).
- Example gallery: one-click sample per task type.
- **Done when:** paste a passage, ask a question, watch the answer stream in.

## Phase 2: Visualize the output (the main point)

- **Token view:** every generated token as a chip colored by probability; hover shows the
  top-5 alternatives and their probabilities.
- **Confidence strip:** sparkline of per-token probability across the answer.
- **Source highlighting:** passage spans the answer reuses, so users can see grounding.
- **Stop reason:** finished with EOS or hit the length cap.

## Phase 3: Compare and evaluate

- **Side-by-side:** base vs fine-tuned on the same prompt, streamed together.
- **Diff view:** word-level diff between the two answers.
- **Eval browser:** held-out eval questions (20 per task) with reference answer, both model
  answers and the judge verdict; filter by task and pass/fail.
- **Dashboard:** pass rate by task, answer-loss/perplexity, base vs fine-tuned charts.

## Phase 4: Extras to make it cool

- **Decline badge:** flags answers like "the passage does not state...".
- **Hallucination hint:** warns when numbers, names or dates in the answer are not in the passage.
- **Command palette** (Ctrl/Cmd+K), keyboard shortcuts, shareable permalinks for a run.
- **Animated token reveal**, gradient accents, skeleton loaders, confetti-free restraint.
- **Export:** copy as Markdown, download a run as JSON, save favorite examples locally.
- **Model "x-ray" mode:** toggle to show per-token entropy and where the model hesitated.

## Phase 5: Quality, accessibility, performance

- Component tests, one end-to-end test of the generate flow, API contract tests.
- Lazy-load charts, cap rendered tokens, debounce settings changes.
- Accessibility pass: screen reader labels, focus order, reduced-motion support.

## Phase 6: Deployment

- Backend in a container on a small GPU or CPU (125M runs on CPU for demos); add rate limiting.
- Frontend on static/Vercel hosting.
- Keep Hugging Face and Modal tokens server-side only.
- Visible disclaimer: **research demo, not legal or financial advice.**

## Risks and open items

- **Model packaging:** the fine-tuned checkpoint lacks tokenizer files and has wrong bos/eos
  ids in its config (should be bos=0, eos=1, pad=2). Fix before the backend loads it.
- **Evaluation:** do not claim the fine-tuned model is better until the base-vs-fine-tuned
  evaluation results are in.
- **Latency:** CPU streaming may feel slow; decide if the demo needs a GPU.
- **Privacy:** pasted passages may be sensitive; do not log them by default.
