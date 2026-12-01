"use client";

/**
 * Responsive app shell: a fixed sidebar from `lg` up, a top bar with a
 * slide-over drawer below. Nav items that need the URL (active state, the
 * login link's ?next=) read usePathname() inside <Suspense>, because with
 * Cache Components URL data is request-time data on dynamic routes.
 */
import Link from "next/link";
import { usePathname } from "next/navigation";
import { type ReactNode, Suspense, useCallback, useEffect, useRef, useState } from "react";

import { Footer } from "@/components/Footer";
import { Logo } from "@/components/Logo";
import { NavIcon } from "@/components/NavIcons";
import { useAuth } from "@/lib/auth";

const NAV = [
  { href: "/", label: "Live feed", icon: NavIcon.live, match: ["/", "/edits"] },
  { href: "/edit-wars", label: "Edit wars", icon: NavIcon.wars, match: ["/edit-wars"] },
  { href: "/trending", label: "Trending", icon: NavIcon.trending, match: ["/trending"] },
  { href: "/analytics", label: "Analytics", icon: NavIcon.analytics, match: ["/analytics"] },
  { href: "/model", label: "Model", icon: NavIcon.model, match: ["/model"] },
  { href: "/health", label: "System health", icon: NavIcon.health, match: ["/health"] },
];

function isActive(match: string[], pathname: string | null): boolean {
  if (!pathname) return false;
  return match.some((m) => (m === "/" ? pathname === "/" : pathname === m || pathname.startsWith(`${m}/`)));
}

function NavList({ pathname, onNavigate }: { pathname: string | null; onNavigate?: () => void }) {
  return (
    <ul className="space-y-0.5">
      {NAV.map(({ href, label, icon: Icon, match }) => {
        const active = isActive(match, pathname);
        return (
          <li key={href}>
            <Link
              href={href}
              onClick={onNavigate}
              aria-current={active ? "page" : undefined}
              className={`flex items-center gap-3 rounded-md px-3 py-2 text-sm ${
                active ? "bg-console-raised font-medium text-ink" : "text-ink-muted hover:bg-console-raised/60 hover:text-ink"
              }`}
            >
              <span className={active ? "text-sev-info" : ""}>
                <Icon />
              </span>
              {label}
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

function ActiveNav({ onNavigate }: { onNavigate?: () => void }) {
  return <NavList pathname={usePathname()} onNavigate={onNavigate} />;
}

function Nav({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav aria-label="Main">
      <Suspense fallback={<NavList pathname={null} onNavigate={onNavigate} />}>
        <ActiveNav onNavigate={onNavigate} />
      </Suspense>
    </nav>
  );
}

function LoginLink({ next, onNavigate }: { next: string | null; onNavigate?: () => void }) {
  return (
    <Link
      href={next && next !== "/login" ? `/login?next=${encodeURIComponent(next)}` : "/login"}
      onClick={onNavigate}
      className="block rounded-md px-3 py-2 text-center text-sm font-medium text-ink ring-1 ring-line-strong hover:bg-console-raised"
    >
      Reviewer log in
    </Link>
  );
}

function LoginLinkHere({ onNavigate }: { onNavigate?: () => void }) {
  return <LoginLink next={usePathname()} onNavigate={onNavigate} />;
}

function SessionBox({ onNavigate }: { onNavigate?: () => void }) {
  const { session, logout } = useAuth();
  if (!session) {
    return (
      <Suspense fallback={<LoginLink next={null} onNavigate={onNavigate} />}>
        <LoginLinkHere onNavigate={onNavigate} />
      </Suspense>
    );
  }
  return (
    <div className="space-y-2 text-sm">
      <p className="truncate text-ink-muted" title={session.email}>
        Reviewer <span className="text-ink">{session.email}</span>
      </p>
      <button
        type="button"
        onClick={logout}
        className="w-full rounded-md px-3 py-1.5 text-ink-muted ring-1 ring-line hover:text-ink"
      >
        Log out
      </button>
    </div>
  );
}

function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <div className="flex h-full flex-col gap-6 px-3 py-4">
      <Link href="/" onClick={onNavigate} aria-label="Revert home" className="px-2 text-ink">
        <Logo />
      </Link>
      <Nav onNavigate={onNavigate} />
      <div className="mt-auto border-t border-line px-1 pt-4">
        <SessionBox onNavigate={onNavigate} />
      </div>
    </div>
  );
}

function MobileDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    panel.current?.querySelector<HTMLElement>("a,button")?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
      <button type="button" aria-label="Close menu" className="absolute inset-0 bg-black/60" onClick={onClose} />
      <div ref={panel} className="absolute inset-y-0 left-0 w-72 max-w-[85%] border-r border-line bg-console-bg">
        <button
          type="button"
          onClick={onClose}
          aria-label="Close menu"
          className="absolute right-2 top-3 rounded-md p-2 text-ink-muted hover:text-ink"
        >
          <NavIcon.close />
        </button>
        <SidebarContent onNavigate={onClose} />
      </div>
    </div>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  return (
    <div className="flex min-h-full flex-1 bg-console-bg text-ink">
      <aside className="sticky top-0 hidden h-dvh w-60 shrink-0 border-r border-line lg:block">
        <SidebarContent />
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b border-line bg-console-bg/90 px-4 backdrop-blur lg:hidden">
          <button
            type="button"
            onClick={() => setOpen(true)}
            aria-label="Open menu"
            aria-expanded={open}
            className="rounded-md p-2 text-ink-muted ring-1 ring-line hover:text-ink"
          >
            <NavIcon.menu />
          </button>
          <Link href="/" aria-label="Revert home">
            <Logo />
          </Link>
        </div>
        <MobileDrawer open={open} onClose={close} />
        <div className="flex flex-1 flex-col">{children}</div>
        <Footer />
      </div>
    </div>
  );
}

/** Standard padded page body for console screens. */
export function Page({ children }: { children: ReactNode }) {
  return <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">{children}</main>;
}
