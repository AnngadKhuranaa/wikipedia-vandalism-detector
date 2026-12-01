"use client";

/**
 * Subscribe to /api/ws/live with automatic reconnect.
 *
 * - Exponential backoff with full jitter (lib/backoff.ts); the attempt
 *   counter resets once a connection has stayed up for STABLE_CONNECTION_MS,
 *   so a flapping server is not hammered at the minimum delay.
 * - Reconnects at once when the browser comes back online.
 * - A close with code 1008 (policy: unknown channel) is a bug, not an outage:
 *   no reconnect.
 * - The message handler is an effect event, so a new handler (new closure
 *   every render) never tears the socket down.
 */
import { useEffect, useEffectEvent, useState } from "react";

import { type Channel, type LiveMessage, parseLiveMessage } from "@/lib/api/live";
import { backoffDelay, STABLE_CONNECTION_MS } from "@/lib/backoff";
import { LIVE_WS_URL } from "@/lib/config";

export type SocketStatus = "connecting" | "open" | "reconnecting" | "closed";

export interface LiveSocketState {
  status: SocketStatus;
  /** Delay before the next attempt, while reconnecting. */
  retryInMs: number | null;
}

const POLICY_VIOLATION = 1008;

export function useLiveSocket(
  channels: readonly Channel[],
  onMessage: (msg: LiveMessage) => void,
  url: string = LIVE_WS_URL,
): LiveSocketState {
  const [state, setState] = useState<LiveSocketState>({ status: "connecting", retryInMs: null });
  const handle = useEffectEvent(onMessage);
  const channelKey = [...channels].sort().join(",");

  useEffect(() => {
    let socket: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;
    let openedAt = 0;
    let stopped = false;

    const connect = () => {
      timer = null;
      setState({ status: attempt === 0 ? "connecting" : "reconnecting", retryInMs: null });
      const ws = new WebSocket(`${url}?channels=${encodeURIComponent(channelKey)}`);
      socket = ws;
      ws.onopen = () => {
        openedAt = Date.now();
        setState({ status: "open", retryInMs: null });
      };
      ws.onmessage = (event) => {
        if (typeof event.data !== "string") return;
        const msg = parseLiveMessage(event.data);
        if (msg) handle(msg);
      };
      ws.onerror = () => ws.close(); // onclose does the retry
      ws.onclose = (event) => {
        if (stopped || socket !== ws) return;
        socket = null;
        if (event.code === POLICY_VIOLATION) {
          setState({ status: "closed", retryInMs: null });
          return;
        }
        if (openedAt && Date.now() - openedAt >= STABLE_CONNECTION_MS) attempt = 0;
        openedAt = 0;
        const delay = backoffDelay(attempt++);
        setState({ status: "reconnecting", retryInMs: delay });
        timer = setTimeout(connect, delay);
      };
    };

    const onOnline = () => {
      if (socket || stopped) return; // connected or connecting
      if (timer) clearTimeout(timer);
      attempt = 0;
      connect();
    };

    connect();
    window.addEventListener("online", onOnline);
    return () => {
      stopped = true;
      window.removeEventListener("online", onOnline);
      if (timer) clearTimeout(timer);
      socket?.close(1000, "unmount");
    };
  }, [url, channelKey]);

  return state;
}
