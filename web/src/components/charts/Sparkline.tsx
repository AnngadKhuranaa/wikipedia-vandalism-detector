"use client";

/**
 * Sparkline: edits per 15-minute bucket. Single series, so no legend; the
 * last value gets an end dot. Hover shows bucket time + count.
 */
import { Area, AreaChart, ResponsiveContainer, Tooltip, YAxis } from "recharts";

import { TooltipBox } from "./ChartTooltip";

const BUCKET_MS = 15 * 60 * 1000;

export function Sparkline({ values, start, color, label, paper = false, height = 40 }: {
  values: number[];
  start: string; // first bucket (ISO)
  color: string;
  label: string;
  paper?: boolean;
  height?: number;
}) {
  const t0 = Date.parse(start);
  const data = values.map((v, i) => ({ i, v, t: t0 + i * BUCKET_MS }));
  const last = data.length - 1;
  const fmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
  return (
    <div style={{ height }} role="img" aria-label={`${label}: ${values.join(", ")} edits per 15 minutes, latest ${values[last] ?? 0}`}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 4, right: 5, bottom: 2, left: 2 }}>
          <YAxis hide domain={[0, (max: number) => Math.max(1, max)]} />
          <Tooltip
            cursor={{ stroke: paper ? "#cfc7b8" : "#474d59", strokeWidth: 1 }}
            content={({ active, payload }) =>
              active && payload?.length ? (
                <TooltipBox
                  paper={paper}
                  title={`${fmt.format(payload[0].payload.t)}, 15 min`}
                  rows={[{ name: "Edits", value: String(payload[0].payload.v), color }]}
                />
              ) : null
            }
          />
          <Area
            type="monotone"
            dataKey="v"
            stroke={color}
            strokeWidth={2}
            fill={color}
            fillOpacity={0.1}
            isAnimationActive={false}
            dot={(p: { index?: number; cx?: number; cy?: number }) =>
              p.index === last && p.cx !== undefined && p.cy !== undefined ? (
                <circle key="end" cx={p.cx} cy={p.cy} r={4} fill={color} stroke={paper ? "#fffdf9" : "#11151c"} strokeWidth={2} />
              ) : (
                <g key={p.index} />
              )
            }
            activeDot={{ r: 4, stroke: paper ? "#fffdf9" : "#11151c", strokeWidth: 2 }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
