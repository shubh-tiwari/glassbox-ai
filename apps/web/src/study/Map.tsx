import * as React from "react";
import type { Traveller } from "./journey";
import type { MapLayout, MapWire, Point } from "./types";

const pathOf = (pts: readonly Point[]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x} ${y}`).join(" ");

/** A small triangle at `tip`, pointing away from `from`. */
function head(from: Point, tip: Point) {
  const dx = tip[0] - from[0];
  const dy = tip[1] - from[1];
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const bx = tip[0] - ux * 8;
  const by = tip[1] - uy * 8;
  return `M${tip[0]} ${tip[1]} L${bx - uy * 3.6} ${by + ux * 3.6} L${bx + uy * 3.6} ${by - ux * 3.6} Z`;
}

function Wire({ wire }: { wire: MapWire }) {
  const { pts, arrow = "end" } = wire;
  const last = pts.length - 1;
  return (
    <g className="map-wire" data-dashed={wire.dashed ? "" : undefined}>
      <path d={pathOf(pts)} />
      {arrow !== "none" ? <path className="map-head" d={head(pts[last - 1]!, pts[last]!)} /> : null}
      {arrow === "both" ? <path className="map-head" d={head(pts[1]!, pts[0]!)} /> : null}
    </g>
  );
}

export interface ArchitectureMapProps {
  readonly layout: MapLayout;
  /** Stage ids in reading order; sets the number on each box and arrow-key order. */
  readonly order: readonly string[];
  readonly shapeOf: (stage: string) => string;
  readonly selected: string;
  readonly onSelect: (stage: string) => void;
  readonly label: string;
  /** Live count appended to the frame's label, such as "× 32 layers". */
  readonly frameNote: string;
  /** What is moving right now. A box lights up while something is inside it. */
  readonly travellers: readonly Traveller[];
}

/** The whole pipeline on one screen. Every box is a button that opens its stage. */
export function ArchitectureMap({ layout, order, shapeOf, selected, onSelect, label, frameNote, travellers }: ArchitectureMapProps) {
  const onKey = (event: React.KeyboardEvent, stage: string) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSelect(stage);
    }
  };
  return (
    <svg className="map" viewBox={`0 0 ${layout.width} ${layout.height}`} role="group" aria-label={label}>
      {layout.frames.map((f) => (
        <g key={f.label} className="map-frame" data-dashed={f.dashed ? "" : undefined}>
          <rect x={f.x} y={f.y} width={f.w} height={f.h} />
          <text x={f.x + 12} y={f.y + f.h - 10}>
            {f.label} {frameNote}
          </text>
        </g>
      ))}
      {layout.wires.map((wire, i) => (
        <Wire key={i} wire={wire} />
      ))}
      {layout.joins.map(([x, y]) => (
        <g key={`${x}-${y}`} className="map-join">
          <circle cx={x} cy={y} r={8} />
          <path d={`M${x - 4.5} ${y}H${x + 4.5}M${x} ${y - 4.5}V${y + 4.5}`} />
        </g>
      ))}
      {layout.labels.map((l) => (
        <text key={`${l.x}-${l.y}`} className="map-label" x={l.x} y={l.y} textAnchor={l.anchor ?? "start"}>
          {l.text}
        </text>
      ))}
      {travellers.map(({ at: [x, y], chip }, i) =>
        chip ? (
          <g key={i} className="map-chip" transform={`translate(${x.toFixed(1)} ${y.toFixed(1)})`}>
            <rect x={-chip.length * 3.4 - 6} y={-9} width={chip.length * 6.8 + 12} height={18} rx={9} />
            <text y={3.5} textAnchor="middle">
              {chip}
            </text>
          </g>
        ) : (
          <circle key={i} className="map-dot" cx={x} cy={y} r={5} />
        ),
      )}
      {layout.nodes.map((node, i) => {
        const live = travellers.some(({ at: [x, y] }) => x >= node.x && x <= node.x + node.w && y >= node.y && y <= node.y + node.h);
        const on = node.stage === selected;
        const number = order.indexOf(node.stage) + 1;
        const shape = shapeOf(node.stage);
        const tight = node.h < 56;
        return (
          <g
            key={i}
            className="map-node"
            data-on={on ? "" : undefined}
            data-live={live ? "" : undefined}
            data-pill={node.pill ? "" : undefined}
            role="button"
            tabIndex={0}
            aria-pressed={on}
            aria-label={`${node.title}: ${shape}`}
            onClick={() => onSelect(node.stage)}
            onKeyDown={(event) => onKey(event, node.stage)}
          >
            <rect x={node.x} y={node.y} width={node.w} height={node.h} />
            {node.pill ? (
              <>
                <text className="map-title" x={node.x + 12} y={node.y + node.h / 2 + 4}>
                  {node.title}
                </text>
                <text className="map-shape" x={node.x + node.w - 12} y={node.y + node.h / 2 + 4} textAnchor="end">
                  {shape}
                </text>
              </>
            ) : (
              <>
                <text className="map-title" x={node.x + 11} y={node.y + (tight ? 20 : 24)}>
                  {node.title}
                </text>
                <text className="map-shape" x={node.x + 11} y={node.y + node.h - (tight ? 11 : 14)}>
                  {shape}
                </text>
                <text className="map-number" x={node.x + node.w - 9} y={node.y + (tight ? 20 : 24)} textAnchor="end">
                  {String(number).padStart(2, "0")}
                </text>
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}
