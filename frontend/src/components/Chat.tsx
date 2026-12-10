"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ACTS, SUGGESTIONS } from "@/lib/acts";
import { streamChat, type HistoryMessage, type Source } from "@/lib/api";
import { LogoMark, Wordmark } from "./Logo";
import { Markdown } from "./Markdown";
import { Sources } from "./Sources";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  act?: string; // collection the router picked
  sources?: Source[];
  status?: "routing" | "streaming" | "done" | "invalid" | "error";
};

const STORAGE_KEY = "kaanunsathi.chat.v1";
const SLOW_START_MS = 8000;
const REPO_URL = "https://github.com/koshishshresthaa/KaanunSathi";

const newId = () => Math.random().toString(36).slice(2);

export function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [slowStart, setSlowStart] = useState(false);
  const [restored, setRestored] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // Restore the conversation from this browser. (The backend is not pinged here: it only wakes
  // when someone asks a question, so visitors who just look around cost nothing.)
  useEffect(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const restored = (JSON.parse(saved) as Message[]).map((m) =>
          m.status === "routing" || m.status === "streaming" ? { ...m, status: "done" as const } : m,
        );
        setMessages(restored);
      }
    } catch {}
    setRestored(true);
  }, []);

  useEffect(() => {
    if (!restored) return; // don't overwrite the saved chat before it has been read back
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
    } catch {}
    if (messages.length) bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, restored]);

  const update = (id: string, patch: (m: Message) => Partial<Message>) =>
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch(m) } : m)));

  const clearChat = useCallback(() => {
    abortRef.current?.abort();
    setMessages([]);
    setInput("");
    window.scrollTo({ top: 0 });
  }, []);

  const send = useCallback(
    async (text: string) => {
      const prompt = text.trim();
      if (!prompt || busy) return;

      // Same as the Streamlit app: typing "clear" clears the chat history.
      if (prompt.toLowerCase() === "clear") {
        clearChat();
        return;
      }

      // Only answered turns go back to the server as history (like st.session_state.messages).
      const history: HistoryMessage[] = messages
        .filter((m) => m.role === "user" || m.status === "done")
        .filter((m, i, arr) => m.role === "assistant" || arr[i + 1]?.role === "assistant")
        .map((m) => ({ role: m.role, content: m.content }));

      const userMsg: Message = { id: newId(), role: "user", content: prompt };
      const botId = newId();
      setMessages((prev) => [...prev, userMsg, { id: botId, role: "assistant", content: "", status: "routing" }]);
      setInput("");
      setBusy(true);
      setSlowStart(false);

      const controller = new AbortController();
      abortRef.current = controller;
      let gotFirstEvent = false;
      const slowTimer = setTimeout(() => !gotFirstEvent && setSlowStart(true), SLOW_START_MS);

      try {
        await streamChat(
          prompt,
          history,
          (event) => {
            if (!gotFirstEvent) {
              gotFirstEvent = true;
              setSlowStart(false);
            }
            switch (event.type) {
              case "route":
                update(botId, () => ({ act: event.collection }));
                break;
              case "sources":
                update(botId, () => ({ sources: event.sources }));
                break;
              case "token":
                update(botId, (m) => ({ content: m.content + event.text, status: "streaming" }));
                break;
              case "invalid":
                update(botId, () => ({ content: event.message, status: "invalid" }));
                break;
              case "error":
                update(botId, () => ({ content: event.message, status: "error" }));
                break;
              case "done":
                update(botId, (m) => (m.status === "invalid" || m.status === "error" ? {} : { status: "done" }));
                break;
            }
          },
          controller.signal,
        );
        if (controller.signal.aborted) {
          update(botId, (m) => ({ status: m.content ? "done" : "error", content: m.content || "Stopped." }));
        }
      } catch (err) {
        update(botId, () => ({ content: (err as Error).message, status: "error" }));
      } finally {
        clearTimeout(slowTimer);
        setSlowStart(false);
        setBusy(false);
        abortRef.current = null;
        inputRef.current?.focus();
      }
    },
    [busy, messages, clearChat],
  );

  const composer = (
    <Composer
      inputRef={inputRef}
      value={input}
      onChange={setInput}
      onSend={() => send(input)}
      onStop={() => abortRef.current?.abort()}
      busy={busy}
      large={messages.length === 0}
    />
  );

  return (
    <div className="flex min-h-full flex-1 flex-col">
      <header className="sticky top-0 z-20 border-b border-line/70 bg-paper/85 backdrop-blur-md dark:border-night-line dark:bg-night/85">
        <div className="mx-auto flex h-16 max-w-5xl items-center justify-between px-5">
          <button onClick={clearChat} className="rounded-lg" aria-label="KaanunSathi home">
            <Wordmark />
          </button>
          <div className="flex items-center gap-2">
            {messages.length > 0 && (
              <button
                onClick={clearChat}
                className="flex items-center gap-1.5 rounded-full border border-line bg-card px-3.5 py-1.5 text-sm font-medium text-ink shadow-sm transition hover:border-ink/30 dark:border-night-line dark:bg-night-card dark:text-paper"
              >
                <PlusIcon /> New chat
              </button>
            )}
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="grid h-9 w-9 place-items-center rounded-full text-muted transition hover:bg-ink/5 hover:text-ink dark:hover:bg-white/5 dark:hover:text-paper"
              aria-label="Source code on GitHub"
            >
              <GitHubIcon />
            </a>
          </div>
        </div>
      </header>

      {messages.length === 0 ? (
        <Welcome composer={composer} onAsk={send} />
      ) : (
        <>
          <main className="mx-auto w-full max-w-3xl flex-1 px-5 pt-8 pb-6">
            <div className="space-y-8">
              {messages.map((m) =>
                m.role === "user" ? (
                  <UserMessage key={m.id} text={m.content} />
                ) : (
                  <AssistantMessage key={m.id} message={m} slowStart={slowStart && m.status === "routing"} />
                ),
              )}
            </div>
            <div ref={bottomRef} className="h-2" />
          </main>
          <div className="sticky bottom-0 z-10 bg-gradient-to-t from-paper from-60% to-transparent pt-6 dark:from-night">
            <div className="mx-auto max-w-3xl px-5 pb-4">
              {composer}
              <Disclaimer />
            </div>
          </div>
        </>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ welcome */

function Welcome({ composer, onAsk }: { composer: React.ReactNode; onAsk: (q: string) => void }) {
  return (
    <main className="flex-1">
      <section className="hero-glow">
        <div className="mx-auto max-w-3xl px-5 pt-16 pb-14 text-center sm:pt-24">
          <div className="mx-auto mb-6 inline-flex items-center gap-2 rounded-full border border-line bg-card/80 px-3 py-1 text-xs font-medium text-muted shadow-sm dark:border-night-line dark:bg-night-card/80">
            <span className="h-1.5 w-1.5 rounded-full bg-crimson" />
            Free · Answers based on Nepal&apos;s official acts
          </div>
          <h1 className="font-display text-[2.6rem] leading-[1.08] font-semibold tracking-tight text-balance text-ink sm:text-6xl dark:text-paper">
            Your friend for <span className="whitespace-nowrap text-crimson italic">law‑related</span> questions
          </h1>
          <p className="mx-auto mt-5 max-w-xl text-[17px] leading-relaxed text-pretty text-muted">
            Ask in your own words and get a clear, simple answer from the law itself, with the exact passages it
            comes from.
          </p>

          <div className="mx-auto mt-9 max-w-2xl text-left">{composer}</div>

          <div className="mx-auto mt-5 flex max-w-2xl flex-wrap justify-center gap-2">
            {SUGGESTIONS.map((s) => (
              <button
                key={s.label}
                onClick={() => onAsk(s.question)}
                className="rounded-full border border-line bg-card px-3.5 py-1.5 text-sm text-ink/80 shadow-sm transition hover:-translate-y-px hover:border-ink/25 hover:text-ink dark:border-night-line dark:bg-night-card dark:text-paper/80 dark:hover:text-paper"
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-5xl px-5 pb-16">
        <div className="mb-5 flex items-end justify-between gap-4 border-b border-line pb-3 dark:border-night-line">
          <div>
            <h2 className="font-display text-2xl font-semibold tracking-tight">Available laws</h2>
            <p className="mt-1 text-sm text-muted">KaanunSathi can currently answer questions about these acts.</p>
          </div>
          <span className="hidden shrink-0 text-sm text-muted sm:block">More laws coming soon</span>
        </div>

        <div className="grid gap-4 sm:grid-cols-3">
          {Object.entries(ACTS).map(([key, act]) => (
            <button
              key={key}
              onClick={() => onAsk(act.question)}
              className="group flex flex-col rounded-2xl border border-line bg-card p-5 text-left shadow-[0_1px_2px_rgb(20_33_61/0.04)] transition hover:-translate-y-0.5 hover:border-ink/20 hover:shadow-[0_8px_24px_-12px_rgb(20_33_61/0.25)] dark:border-night-line dark:bg-night-card dark:hover:border-white/20"
            >
              <div className="flex items-center justify-between">
                <div className="grid h-10 w-10 place-items-center rounded-xl bg-ink text-paper dark:bg-[#1c2a4a]">
                  <ActIcon act={key} />
                </div>
                <span className="text-xs font-medium text-muted">{act.year}</span>
              </div>
              <div className="mt-4 font-display text-xl font-semibold tracking-tight">{act.title}</div>
              <p className="mt-1 text-sm text-muted">{act.blurb}</p>
              <div className="mt-4 flex flex-wrap gap-1.5">
                {act.topics.map((t) => (
                  <span
                    key={t}
                    className="rounded-md bg-ink/[0.05] px-2 py-0.5 text-xs text-ink/75 dark:bg-white/[0.06] dark:text-paper/75"
                  >
                    {t}
                  </span>
                ))}
              </div>
              <div className="mt-auto flex items-center gap-1 pt-5 text-sm font-medium text-crimson">
                Ask about this act
                <span className="transition group-hover:translate-x-0.5" aria-hidden>
                  →
                </span>
              </div>
            </button>
          ))}
        </div>

        <div className="mt-14 grid gap-6 sm:grid-cols-3">
          {[
            ["Ask in plain words", "No legal jargon needed. Ask the way you would ask a friend."],
            ["Get a clear answer", "KaanunSathi finds the right act and explains what it says."],
            ["Check the source", "Every answer shows the passages of the law it is based on."],
          ].map(([title, body], i) => (
            <div key={title} className="flex gap-3">
              <div className="grid h-7 w-7 shrink-0 place-items-center rounded-full border border-line font-display text-sm font-semibold dark:border-night-line">
                {i + 1}
              </div>
              <div>
                <div className="font-medium">{title}</div>
                <p className="mt-0.5 text-sm text-muted">{body}</p>
              </div>
            </div>
          ))}
        </div>

        <footer className="mt-16 border-t border-line pt-6 text-center text-xs text-muted dark:border-night-line">
          KaanunSathi gives general information, not legal advice. Always check the official act or a lawyer for
          important decisions.
        </footer>
      </section>
    </main>
  );
}

/* ------------------------------------------------------------------ composer */

function Composer({
  inputRef,
  value,
  onChange,
  onSend,
  onStop,
  busy,
  large,
}: {
  inputRef: React.RefObject<HTMLTextAreaElement | null>;
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onStop: () => void;
  busy: boolean;
  large: boolean;
}) {
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        onSend();
      }}
      className={`flex items-end gap-2 rounded-2xl border border-line bg-card shadow-[0_12px_40px_-16px_rgb(20_33_61/0.25)] transition focus-within:border-ink/40 focus-within:ring-4 focus-within:ring-ink/[0.06] dark:border-night-line dark:bg-night-card dark:focus-within:border-white/30 ${
        large ? "p-2.5" : "p-2"
      }`}
    >
      <textarea
        ref={inputRef}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            onSend();
          }
        }}
        placeholder={large ? "e.g. How many days of annual leave do I get?" : "Ask a follow-up question…"}
        rows={1}
        maxLength={1000}
        className={`max-h-48 flex-1 resize-none bg-transparent px-3 outline-none [field-sizing:content] placeholder:text-muted/70 ${
          large ? "min-h-12 py-3 text-[17px]" : "min-h-10 py-2.5 text-[15px]"
        }`}
        aria-label="Your question"
      />
      {busy ? (
        <button
          type="button"
          onClick={onStop}
          className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-ink/10 text-ink transition hover:bg-ink/15 dark:bg-white/10 dark:text-paper"
          aria-label="Stop"
        >
          <span className="h-3 w-3 rounded-[3px] bg-current" />
        </button>
      ) : (
        <button
          type="submit"
          disabled={!value.trim()}
          className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-ink text-paper transition hover:bg-[#0b1630] disabled:cursor-not-allowed disabled:opacity-30 dark:bg-paper dark:text-ink"
          aria-label="Send"
        >
          <ArrowUpIcon />
        </button>
      )}
    </form>
  );
}

function Disclaimer() {
  return (
    <p className="mt-2 text-center text-xs text-muted">
      KaanunSathi can make mistakes. Check important information in the official act.
    </p>
  );
}

/* ------------------------------------------------------------------ messages */

function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-ink px-4 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap text-paper shadow-sm dark:bg-[#1c2a4a]">
        {text}
      </div>
    </div>
  );
}

function AssistantMessage({ message: m, slowStart }: { message: Message; slowStart: boolean }) {
  const act = m.act ? ACTS[m.act] : undefined;
  const [copied, setCopied] = useState(false);

  return (
    <div className="flex gap-3.5">
      <LogoMark className="mt-0.5 h-8 w-8 shrink-0" />
      <div className="min-w-0 flex-1">
        {act && (
          <div className="mb-2 inline-flex items-center gap-1.5 rounded-full border border-line bg-card px-2.5 py-0.5 text-xs font-medium text-ink/80 dark:border-night-line dark:bg-night-card dark:text-paper/80">
            <span className="h-1.5 w-1.5 rounded-full bg-crimson" />
            {act.title}, {act.year}
          </div>
        )}

        {m.status === "routing" && !m.content ? (
          <div className="flex items-center gap-2.5 py-1.5 text-sm text-muted">
            <TypingDots />
            {slowStart
              ? "Waking up the server. This can take up to a minute the first time…"
              : act
                ? "Reading the act…"
                : "Finding the right law…"}
          </div>
        ) : m.status === "invalid" ? (
          <Notice tone="amber" title="I can't answer that one">
            {m.content} I can help with questions about the Labour Act, Passport Act and Election Commission Act.
          </Notice>
        ) : m.status === "error" ? (
          <Notice tone="red" title="Something went wrong">
            {m.content}
          </Notice>
        ) : (
          <div className="text-ink dark:text-paper/90">
            <Markdown>{m.content}</Markdown>
            {m.status === "streaming" && (
              <span className="ml-0.5 inline-block h-4 w-[3px] animate-pulse rounded-full bg-crimson align-middle" />
            )}
          </div>
        )}

        {m.status === "done" && (
          <div className="mt-3 flex flex-wrap items-start gap-2">
            <button
              onClick={() => {
                navigator.clipboard?.writeText(m.content);
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              }}
              className="flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs text-muted transition hover:bg-ink/5 hover:text-ink dark:hover:bg-white/5 dark:hover:text-paper"
            >
              <CopyIcon /> {copied ? "Copied" : "Copy"}
            </button>
          </div>
        )}

        {m.sources && m.sources.length > 0 && (m.status === "done" || m.status === "streaming") && (
          <Sources sources={m.sources} />
        )}
      </div>
    </div>
  );
}

function Notice({ tone, title, children }: { tone: "amber" | "red"; title: string; children: React.ReactNode }) {
  const styles =
    tone === "red"
      ? "border-red-200 bg-red-50/80 text-red-900 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-100"
      : "border-amber-200 bg-amber-50/80 text-amber-950 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-100";
  return (
    <div className={`rounded-xl border px-4 py-3 text-sm leading-relaxed ${styles}`}>
      <div className="mb-0.5 font-semibold">{title}</div>
      {children}
    </div>
  );
}

/* ------------------------------------------------------------------ icons */

function TypingDots() {
  return (
    <span className="inline-flex gap-1" aria-hidden>
      {[0, 150, 300].map((d) => (
        <span key={d} className="h-1.5 w-1.5 animate-bounce rounded-full bg-crimson/70" style={{ animationDelay: `${d}ms` }} />
      ))}
    </span>
  );
}

const iconProps = {
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.8,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
};

function ArrowUpIcon() {
  return (
    <svg {...iconProps} strokeWidth={2.2} className="h-5 w-5">
      <path d="M12 19V5M5.5 11.5 12 5l6.5 6.5" />
    </svg>
  );
}

function PlusIcon() {
  return (
    <svg {...iconProps} strokeWidth={2} className="h-4 w-4">
      <path d="M12 5v14M5 12h14" />
    </svg>
  );
}

function CopyIcon() {
  return (
    <svg {...iconProps} className="h-3.5 w-3.5">
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15V6a2 2 0 0 1 2-2h9" />
    </svg>
  );
}

function GitHubIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" className="h-5 w-5" aria-hidden>
      <path d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.7c-2.78.6-3.37-1.34-3.37-1.34-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.9 1.52 2.34 1.08 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.56-1.11-4.56-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.65 0 0 .84-.27 2.75 1.02a9.6 9.6 0 0 1 5 0c1.91-1.29 2.75-1.02 2.75-1.02.55 1.38.2 2.4.1 2.65.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.68-4.57 4.93.36.31.68.92.68 1.85v2.74c0 .27.18.58.69.48A10 10 0 0 0 12 2Z" />
    </svg>
  );
}

/** Line icons for the act cards: briefcase (labour), passport, ballot box (elections). */
function ActIcon({ act }: { act: string }) {
  const paths: Record<string, string> = {
    TheLaborAct: "M9 7V5.5A1.5 1.5 0 0 1 10.5 4h3A1.5 1.5 0 0 1 15 5.5V7M4 7h16v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V7Zm0 5h16",
    PassportAct:
      "M7 3h10a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Zm5 5.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5ZM9 17h6",
    ElectionCommissionAct: "M4 11h16v8a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1v-8Zm5 0V4h6v7m-6-3h6M9 15h6",
  };
  return (
    <svg {...iconProps} className="h-5 w-5">
      <path d={paths[act] ?? paths.TheLaborAct} />
    </svg>
  );
}
