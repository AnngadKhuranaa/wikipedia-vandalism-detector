/**
 * The edit's diff. `html` is the API's output: MediaWiki compare rows
 * sanitised server-side with an allow-list (services/api/src/api/diffs.py),
 * so no script, link, style or event handler can reach this page.
 */
// MediaWiki's compare API returns rows only; its own pages add this colgroup.
// Without it the first row (line numbers, colspan=2) makes a fixed-layout
// table split all four columns evenly.
const COLGROUP =
  '<colgroup><col class="diff-marker"><col class="diff-content"><col class="diff-marker"><col class="diff-content"></colgroup>';

export function withColgroup(html: string): string {
  return html.includes("<colgroup") ? html : html.replace('<table class="diff">', `<table class="diff">${COLGROUP}`);
}

export function DiffView({ html, error, wikipediaUrl }: { html: string | null; error: string | null; wikipediaUrl: string }) {
  if (!html) {
    return (
      <p className="text-sm text-ink-muted">
        Diff not available{error ? ` (${error})` : ""}.{" "}
        <a href={wikipediaUrl} target="_blank" rel="noreferrer" className="text-ink underline underline-offset-2">
          View it on Wikipedia
        </a>
        .
      </p>
    );
  }
  return (
    <div className="-mx-2 overflow-x-auto">
      {/* Sanitised by the API (nh3 allow-list); see the comment above. */}
      <div dangerouslySetInnerHTML={{ __html: withColgroup(html) }} />
    </div>
  );
}
