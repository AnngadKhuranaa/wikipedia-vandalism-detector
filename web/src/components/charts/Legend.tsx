/** Legend: swatch beside text; text stays in ink (never the series colour). */
export function Legend({ items, paper = false }: { items: { name: string; color: string; shape?: "line" | "box" }[]; paper?: boolean }) {
  return (
    <ul className={`flex flex-wrap gap-x-4 gap-y-1 text-xs ${paper ? "text-paper-muted" : "text-ink-muted"}`}>
      {items.map((i) => (
        <li key={i.name} className="inline-flex items-center gap-1.5">
          <span
            aria-hidden="true"
            className={i.shape === "line" ? "inline-block h-0.5 w-3.5 rounded" : "inline-block h-2.5 w-3 rounded-sm"}
            style={{ background: i.color }}
          />
          {i.name}
        </li>
      ))}
    </ul>
  );
}
