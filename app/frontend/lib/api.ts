export type ModelId = "base" | "finetuned";
export type StopReason = "eos" | "length" | "cancelled";

export interface Top5 {
  token: string;
  id: number;
  prob: number;
}
export interface TokenEvent {
  type: "token";
  i: number;
  id: number;
  text: string;
  prob: number;
  entropy: number;
  top5: Top5[];
}
export interface MetaEvent {
  type: "meta";
  model: ModelId;
  prompt_tokens: number;
  budget: number;
  device: string;
  capped: boolean;
}
export interface EosEvent {
  type: "eos";
  prob: number;
  entropy: number;
  top5: Top5[];
}
export interface DoneEvent {
  type: "done";
  stop_reason: StopReason;
  n_tokens: number;
  text: string;
}
export interface ErrorEvent {
  type: "error";
  code: string;
  message: string;
}
export type GenEvent = MetaEvent | TokenEvent | EosEvent | DoneEvent | ErrorEvent;

export interface GenParams {
  model: ModelId;
  passage: string;
  instruction: string;
  temperature: number;
  top_p: number;
  max_new_tokens: number;
  seed?: number | null;
}

export interface ModelInfo {
  id: ModelId;
  label: string;
  available: boolean;
  loaded: boolean;
}
export interface Example {
  id: string;
  task: TaskId;
  label: string;
  source: string;
  passage: string;
  instruction: string;
  reference: string;
}
export type TaskId = "qa" | "extract" | "summarize" | "rewrite" | "unanswerable";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function errorText(res: Response): Promise<string> {
  try {
    const j = await res.json();
    if (typeof j.detail === "string") return j.detail;
    if (Array.isArray(j.detail)) return j.detail.map((d: { msg?: string }) => d.msg).join("; ");
  } catch {
    /* fall through */
  }
  return `Request failed (${res.status})`;
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${API}${path}`, { signal });
  if (!res.ok) throw new Error(await errorText(res));
  return res.json() as Promise<T>;
}

export async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw new Error(await errorText(res));
  return res.json() as Promise<T>;
}

/** POST to the SSE endpoint and call onEvent for each parsed event. Abort via the signal. */
export async function streamGenerate(
  params: GenParams,
  onEvent: (e: GenEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(await errorText(res));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const line = chunk.split("\n").find((l) => l.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)) as GenEvent);
    }
  }
}
