// Client for the KaanunSathi FastAPI backend (api.py).

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type Source = { text: string; layer: number };

export type ChatEvent =
  | { type: "route"; collection: string }
  | { type: "sources"; sources: Source[] }
  | { type: "token"; text: string }
  | { type: "invalid"; message: string }
  | { type: "error"; message: string }
  | { type: "done" };

export type HistoryMessage = { role: "user" | "assistant"; content: string };

/** Wake the backend early (free hosting sleeps when idle). Errors are ignored. */
export function pingBackend(): void {
  fetch(`${API_URL}/api/health`, { cache: "no-store" }).catch(() => {});
}

/** POST /api/chat and call onEvent for each newline-delimited JSON event as it arrives. */
export async function streamChat(
  message: string,
  history: HistoryMessage[],
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history }),
      signal,
    });
  } catch (err) {
    if (signal?.aborted) return;
    throw new Error("Can't reach the KaanunSathi server. It may be starting up. Please try again in a minute.", {
      cause: err,
    });
  }

  if (!res.ok || !res.body) {
    let detail = `Server error (${res.status}).`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") detail = data.detail;
    } catch {}
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline: number;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) onEvent(JSON.parse(line) as ChatEvent);
    }
  }
}
