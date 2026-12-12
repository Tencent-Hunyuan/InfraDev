import { useState } from "react";
import { fmtCost, fmtTime, leaderboard, modelLabel, type Model, type SlimCell } from "../lib/metrics";
import { modelColor, providerLogo } from "../lib/colors";
import { url } from "../lib/url";

type Props = {
  models: Model[];
  cells: SlimCell[];
  projects: { id: string; name: string }[];
};

type Axis = "cost" | "time";
type Point = { id: string; name: string; logo?: string; x: number; y: number; px: number; py: number; frontier: boolean };
type Box = { x: number; y: number; w: number; h: number };

const W = 1000;
const H = 460;
const M = { top: 34, right: 28, bottom: 64, left: 64 };
const GREEN = "#16a34a";
const COST_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];
const TIME_TICKS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360];

const tickLabel = (axis: Axis, v: number) =>
  axis === "cost" ? (v >= 1 ? `$${v}` : `$${v.toFixed(2)}`) : v < 60 ? `${v}m` : `${+(v / 60).toFixed(1)}h`;

// Lower x and higher y are better; a point is on the frontier when every cheaper
// point resolves strictly fewer tasks.
function frontierIds(points: { id: string; x: number; y: number }[]): Set<string> {
  const ids = new Set<string>();
  let best = -Infinity;
  for (const p of [...points].sort((a, b) => a.x - b.x || b.y - a.y)) {
    if (p.y > best) {
      ids.add(p.id);
      best = p.y;
    }
  }
  return ids;
}

const overlaps = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

function Mark({ p, size }: { p: Point; size: number }) {
  return p.logo ? (
    <image href={url(p.logo)} x={p.px - size / 2} y={p.py - size / 2} width={size} height={size} />
  ) : (
    <rect x={p.px - size / 3} y={p.py - size / 3} width={(size * 2) / 3} height={(size * 2) / 3} rx={3} fill={modelColor[p.id] ?? "#94a3b8"} />
  );
}

export default function ParetoFrontier({ models, cells, projects }: Props) {
  const [project, setProject] = useState("all");
  const [axis, setAxis] = useState<Axis>("cost");
  const options = [{ id: "all", name: "All" }, ...projects];

  const raw = leaderboard(models, cells, project)
    .map((r) => ({
      id: r.model.id,
      name: modelLabel(r.model),
      logo: providerLogo[r.model.provider],
      x: axis === "cost" ? r.meanCost : r.meanTime != null ? r.meanTime / 60 : null,
      y: r.resolvedPct,
    }))
    .filter((p): p is { id: string; name: string; logo?: string; x: number; y: number } => p.x != null && p.x > 0);
  const onFrontier = frontierIds(raw);

  const plotW = W - M.left - M.right;
  const plotH = H - M.top - M.bottom;
  const xs = raw.map((p) => p.x);
  const ys = raw.map((p) => p.y);
  const lo = Math.min(...xs) / 1.5;
  const hi = Math.max(...xs) * 1.5;
  const y0 = Math.max(0, Math.floor((Math.min(...ys) - 8) / 10) * 10);
  const y1 = Math.min(100, Math.ceil((Math.max(...ys) + 6) / 10) * 10);
  // Reversed log scale: the most expensive model sits on the left.
  const sx = (v: number) => M.left + ((Math.log(hi) - Math.log(v)) / (Math.log(hi) - Math.log(lo))) * plotW;
  const sy = (v: number) => M.top + ((y1 - v) / (y1 - y0)) * plotH;

  const points: Point[] = raw.map((p) => ({ ...p, px: sx(p.x), py: sy(p.y), frontier: onFrontier.has(p.id) }));
  const line = points.filter((p) => p.frontier).sort((a, b) => a.px - b.px);
  const vertices = line.length
    ? [{ px: M.left, py: line[0].py }, ...line, { px: W - M.right, py: line[line.length - 1].py }]
    : [];
  const path = vertices.map((v, i) => `${i ? "L" : "M"}${v.px},${v.py}`).join(" ");

  const xTicks = (axis === "cost" ? COST_TICKS : TIME_TICKS).filter((t) => t >= lo && t <= hi);
  const yTicks: number[] = [];
  for (let t = y0; t <= y1; t += 10) yTicks.push(t);

  // Labels go right of the marker (left when they would leave the plot), nudged
  // vertically until they clear the markers, the frontier line and the labels
  // already placed.
  const markers: Box[] = points.map((p) => (p.frontier ? { x: p.px - 16, y: p.py - 16, w: 32, h: 32 } : { x: p.px - 11, y: p.py - 11, w: 22, h: 22 }));
  const segments: Box[] = vertices.slice(1).map((b, i) => {
    const a = vertices[i];
    return { x: Math.min(a.px, b.px), y: Math.min(a.py, b.py) - 3, w: Math.abs(b.px - a.px), h: Math.abs(b.py - a.py) + 6 };
  });
  const placed: Box[] = [];
  const labels = [...points]
    .sort((a, b) => Number(b.frontier) - Number(a.frontier) || a.py - b.py)
    .map((p) => {
      const w = p.name.length * 6.9 + (p.frontier ? 18 : 6);
      const h = 22;
      const gap = p.frontier ? 22 : 16;
      const right = p.px + gap + w <= W - M.right;
      const x = right ? p.px + gap : p.px - gap - w;
      let box: Box = { x, y: p.py - h / 2, w, h };
      for (const dy of [0, -26, 26, -52, 52]) {
        const candidate = { x, y: p.py - h / 2 + dy, w, h };
        const clear =
          !placed.some((b) => overlaps(b, candidate)) &&
          !markers.some((b, i) => points[i].id !== p.id && overlaps(b, candidate)) &&
          (p.frontier || !segments.some((b) => overlaps(b, candidate)));
        if (clear) {
          box = candidate;
          break;
        }
      }
      placed.push(box);
      return { p, box };
    });

  const value = (p: Point) => (axis === "cost" ? fmtCost(p.x) : fmtTime(p.x * 60));

  return (
    <div className="pf-card">
      <div className="pf-head">
        <span className="pf-badge">
          {line.length} of {points.length} models on the frontier
        </span>
        <div className="pf-controls">
          <div className="seg" role="tablist" aria-label="Project">
            {options.map((o) => (
              <button key={o.id} className={project === o.id ? "on" : ""} onClick={() => setProject(o.id)}>
                {o.name}
              </button>
            ))}
          </div>
          <div className="seg" role="tablist" aria-label="Horizontal axis">
            <button className={axis === "cost" ? "on" : ""} onClick={() => setAxis("cost")}>Cost</button>
            <button className={axis === "time" ? "on" : ""} onClick={() => setAxis("time")}>Time</button>
          </div>
        </div>
      </div>
      {points.length === 0 ? (
        <p className="muted small">No run in this view recorded {axis === "cost" ? "a cost" : "a time"}.</p>
      ) : (
        <svg className="pf-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Pareto frontier of % Resolved against mean cost or time per task">
          <text x={8} y={M.top - 16} className="pf-axis-title">% Resolved</text>
          {yTicks.map((t) => (
            <g key={`y${t}`}>
              <line x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} className="pf-grid" />
              <text x={M.left - 10} y={sy(t) + 4} textAnchor="end" className="pf-tick">{t}%</text>
            </g>
          ))}
          {xTicks.map((t) => (
            <g key={`x${t}`}>
              <line x1={sx(t)} x2={sx(t)} y1={M.top} y2={H - M.bottom} className="pf-grid" />
              <text x={sx(t)} y={H - M.bottom + 20} textAnchor="middle" className="pf-tick">{tickLabel(axis, t)}</text>
            </g>
          ))}
          <line x1={M.left} x2={M.left} y1={M.top} y2={H - M.bottom} className="pf-axis" />
          <text x={M.left + plotW / 2} y={H - 12} textAnchor="middle" className="pf-axis-title mono">
            {axis === "cost" ? "Mean cost per task (USD, log scale)" : "Mean time per task (log scale)"}
          </text>
          {path && <path d={path} fill="none" stroke={GREEN} strokeWidth={2.5} strokeLinejoin="round" />}
          {points.filter((p) => !p.frontier).map((p) => (
            <g key={p.id} opacity={0.5}>
              <rect x={p.px - 11} y={p.py - 11} width={22} height={22} rx={5} className="pf-marker" />
              <Mark p={p} size={14} />
              <title>{`${p.name}: ${p.y.toFixed(1)}% resolved, ${value(p)}`}</title>
            </g>
          ))}
          {line.map((p) => (
            <g key={p.id}>
              <rect x={p.px - 16} y={p.py - 16} width={32} height={32} rx={7} fill="#fff" stroke={GREEN} strokeWidth={2} />
              <Mark p={p} size={20} />
              <title>{`${p.name}: ${p.y.toFixed(1)}% resolved, ${value(p)}`}</title>
            </g>
          ))}
          {labels.map(({ p, box }) =>
            p.frontier ? (
              <g key={`l${p.id}`}>
                <rect x={box.x} y={box.y} width={box.w} height={box.h} rx={6} className="pf-label-box" />
                <text x={box.x + 9} y={box.y + 15} className="pf-label">{p.name}</text>
              </g>
            ) : (
              <text key={`l${p.id}`} x={box.x + 3} y={box.y + 15} className="pf-label muted-label">{p.name}</text>
            ),
          )}
        </svg>
      )}
      <p className="muted small pf-note">
        A model is on the frontier when no other model resolves at least as many tasks for less. Means leave out runs
        that did not record {axis === "cost" ? "a cost" : "a time"}.
      </p>
    </div>
  );
}
