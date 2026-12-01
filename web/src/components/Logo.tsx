/**
 * Revert's mark: an original circular "undo" arrow (SPEC §12). Drawn here,
 * not taken from any Wikipedia/Wikimedia asset. Arc of 290° from the top,
 * clockwise, with the arrowhead at the top pointing back (counter-clockwise).
 */
export function LogoMark({ size = 28, className }: { size?: number; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <path
        d="M17 6.05 A10 10 0 1 1 6.6 12.58"
        stroke="currentColor"
        strokeWidth="2.75"
        strokeLinecap="round"
      />
      <path d="M10.6 6 L17.6 1.9 L17.6 10.1 Z" fill="currentColor" strokeLinejoin="round" />
      <circle cx="16" cy="16" r="2.6" fill="var(--color-sev-high)" />
    </svg>
  );
}

export function Logo({ className }: { className?: string }) {
  return (
    <span className={`inline-flex items-center gap-2 ${className ?? ""}`}>
      <LogoMark />
      <span className="text-lg font-semibold tracking-tight">Revert</span>
    </span>
  );
}
