"use client";

import { useState } from "react";

import type { Source } from "@/lib/api";
import { Markdown } from "./Markdown";

/** The passages retrieved for the question (main.py's "See Retrieved Context"). */
export function Sources({ sources }: { sources: Source[] }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-3">
      <button
        onClick={() => setOpen((o) => !o)}
        className="group inline-flex items-center gap-2 rounded-full border border-line bg-card py-1 pr-3 pl-1.5 text-xs font-medium text-ink/80 transition hover:border-ink/25 hover:text-ink dark:border-night-line dark:bg-night-card dark:text-paper/80 dark:hover:text-paper"
        aria-expanded={open}
      >
        <span className="flex -space-x-1.5">
          {sources.slice(0, 3).map((_, i) => (
            <span
              key={i}
              className="grid h-5 w-5 place-items-center rounded-full border-2 border-card bg-ink text-[10px] text-paper dark:border-night-card dark:bg-[#1c2a4a]"
            >
              {i + 1}
            </span>
          ))}
        </span>
        {sources.length} source{sources.length === 1 ? "" : "s"} from the law
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth={2}
          className={`h-3.5 w-3.5 transition-transform ${open ? "rotate-180" : ""}`}
          aria-hidden
        >
          <path d="m6 9 6 6 6-6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>

      {open && (
        <ol className="mt-3 grid gap-2.5">
          {sources.map((s, i) => (
            <li
              key={i}
              className="rounded-xl border border-line bg-card p-4 dark:border-night-line dark:bg-night-card"
            >
              <div className="mb-2 flex items-center gap-2 text-xs">
                <span className="grid h-5 w-5 place-items-center rounded-full bg-ink text-[10px] font-medium text-paper dark:bg-[#1c2a4a]">
                  {i + 1}
                </span>
                <span
                  className={`rounded-md px-1.5 py-0.5 font-medium ${
                    s.layer === 0
                      ? "bg-crimson/10 text-crimson dark:bg-crimson/20 dark:text-[#ff8a9c]"
                      : "bg-ink/[0.06] text-ink/70 dark:bg-white/[0.07] dark:text-paper/70"
                  }`}
                >
                  {s.layer === 0 ? "From the act" : "Summary of related sections"}
                </span>
              </div>
              <div className="max-h-64 overflow-y-auto text-[13.5px] leading-relaxed text-ink/80 dark:text-paper/75 [&_.answer]:text-[13.5px] [&_.answer]:leading-relaxed">
                {s.layer === 0 ? <p className="whitespace-pre-wrap">{s.text.trim()}</p> : <Markdown>{s.text}</Markdown>}
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
