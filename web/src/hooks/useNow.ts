"use client";

/**
 * A shared clock for live timers, ticking every second while anything is
 * subscribed. useSyncExternalStore with a null server snapshot: nothing reads
 * the time during prerender (Cache Components forbids Date.now() there), and
 * hydration matches; the real time appears right after.
 */
import { useSyncExternalStore } from "react";

let now = 0;
const listeners = new Set<() => void>();
let timer: ReturnType<typeof setInterval> | null = null;

function subscribe(listener: () => void) {
  listeners.add(listener);
  if (!timer) {
    now = Date.now();
    timer = setInterval(() => {
      now = Date.now();
      for (const l of listeners) l();
    }, 1000);
  }
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0 && timer) {
      clearInterval(timer);
      timer = null;
    }
  };
}

function snapshot(): number {
  if (!timer) now = Date.now();
  return now;
}

export function useNow(): number | null {
  return useSyncExternalStore(subscribe, snapshot, () => null);
}
