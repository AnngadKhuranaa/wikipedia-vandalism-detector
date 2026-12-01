import type { ReactNode } from "react";

/** The table view every chart offers (accessibility + exact values). */
export function DataTable({ caption, columns, rows, paper = false }: {
  caption: string;
  columns: string[];
  rows: ReactNode[][];
  paper?: boolean;
}) {
  return (
    <details className={`mt-3 text-xs ${paper ? "text-paper-muted" : "text-ink-muted"}`}>
      <summary className={`cursor-pointer ${paper ? "hover:text-paper-ink" : "hover:text-ink"}`}>Show as table</summary>
      <div className="mt-2 max-h-72 overflow-auto">
        <table className="w-full text-left">
          <caption className="sr-only">{caption}</caption>
          <thead>
            <tr className={paper ? "border-b border-paper-line" : "border-b border-line"}>
              {columns.map((c, i) => (
                <th key={c} scope="col" className={`py-1 pr-3 font-medium ${i > 0 ? "text-right" : ""}`}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className={`font-mono tabular ${paper ? "text-paper-ink" : "text-ink"}`}>
            {rows.map((r, i) => (
              <tr key={i} className={paper ? "border-b border-paper-line/60" : "border-b border-line/60"}>
                {r.map((cell, j) => (
                  <td key={j} className={`py-1 pr-3 ${j > 0 ? "text-right" : "font-sans"}`}>
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
