export function Footer() {
  return (
    <footer className="border-t border-line px-6 py-5 text-xs text-ink-muted">
      <p>
        Not affiliated with the Wikimedia Foundation. Edit content © Wikipedia contributors,{" "}
        <a
          href="https://creativecommons.org/licenses/by-sa/4.0/"
          className="underline underline-offset-2 hover:text-ink"
          rel="license noreferrer"
          target="_blank"
        >
          CC BY-SA
        </a>
        .
      </p>
    </footer>
  );
}
