/** KaanunSathi mark: scales of justice on a navy tile, with a crimson pivot. */
export function LogoMark({ className = "h-9 w-9" }: { className?: string }) {
  return (
    <svg viewBox="0 0 40 40" className={className} aria-hidden>
      <rect width="40" height="40" rx="11" className="fill-ink dark:fill-[#1c2a4a]" />
      <g fill="none" stroke="#F7F5F0" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
        <path d="M20 10.5v19M14 29.5h12M11 14.5h18" />
        <path d="M11 14.5 7.5 22h7L11 14.5ZM29 14.5 25.5 22h7L29 14.5Z" />
        <path d="M7.5 22a3.5 2 0 0 0 7 0M25.5 22a3.5 2 0 0 0 7 0" />
      </g>
      <circle cx="20" cy="11" r="2.4" fill="#C8102E" />
    </svg>
  );
}

export function Wordmark() {
  return (
    <div className="flex items-center gap-2.5">
      <LogoMark />
      <div className="leading-none">
        <div className="font-display text-[19px] font-semibold tracking-tight text-ink dark:text-paper">
          KaanunSathi
        </div>
        <div className="mt-1 font-deva text-[11px] text-muted">कानुन साथी</div>
      </div>
    </div>
  );
}
