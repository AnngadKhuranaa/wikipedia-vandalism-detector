"use client";

/**
 * Reviewer session: the API's bearer token, kept in localStorage so it
 * survives reloads and is shared by tabs (the "storage" event syncs them).
 *
 * Trade-off: a token in localStorage is readable by any script on the page,
 * so the page must not run untrusted script. The one untrusted HTML we render
 * (diffs) is sanitised server-side against an allow-list. The token is
 * short-lived (api.jwt_ttl_minutes) and expiry is checked here as well.
 *
 * useSyncExternalStore with a null server snapshot: the server render and the
 * first client render agree (logged out), then the stored session appears.
 */
import { createContext, type ReactNode, use, useCallback, useMemo, useSyncExternalStore } from "react";

import { api } from "@/lib/api/client";

const KEY = "revert.session";
const CHANGE = "revert-session-change";

export interface Session {
  token: string;
  email: string;
  expiresAt: string;
}

let cachedRaw: string | null = null;
let cachedSession: Session | null = null;

function read(): Session | null {
  const raw = window.localStorage.getItem(KEY);
  if (raw !== cachedRaw) {
    cachedRaw = raw;
    try {
      cachedSession = raw ? (JSON.parse(raw) as Session) : null;
    } catch {
      cachedSession = null;
    }
  }
  if (cachedSession && Date.parse(cachedSession.expiresAt) <= Date.now()) return null;
  return cachedSession;
}

function write(session: Session | null) {
  if (session) window.localStorage.setItem(KEY, JSON.stringify(session));
  else window.localStorage.removeItem(KEY);
  window.dispatchEvent(new Event(CHANGE));
}

function subscribe(onChange: () => void) {
  window.addEventListener("storage", onChange);
  window.addEventListener(CHANGE, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(CHANGE, onChange);
  };
}

interface AuthValue {
  session: Session | null;
  login: (email: string, password: string) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const session = useSyncExternalStore(subscribe, read, () => null);

  const login = useCallback(async (email: string, password: string) => {
    const token = await api.login(email, password);
    const me = await api.me(token.access_token);
    write({ token: token.access_token, email: me.email, expiresAt: token.expires_at });
  }, []);
  const logout = useCallback(() => write(null), []);

  const value = useMemo(() => ({ session, login, logout }), [session, login, logout]);
  return <AuthContext value={value}>{children}</AuthContext>;
}

export function useAuth(): AuthValue {
  const value = use(AuthContext);
  if (!value) throw new Error("useAuth must be used inside <AuthProvider>");
  return value;
}
