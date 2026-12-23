import * as React from "react";
import { PlayerBar, usePlayer } from "../components/motion";
import { journeyAt, journeySeconds } from "../study/journey";
import { ArchitectureMap } from "../study/Map";
import { StageView } from "../study/StageView";
import { go } from "../study/route";
import type { Track } from "../study/types";
import "../study/study.css";

export interface TrackPageProps<C> {
  readonly track: Track<C>;
  readonly order: readonly string[];
  readonly ctx: C;
  /** Stage id from the address bar, if any. */
  readonly stage: string | null;
  readonly title: string;
  readonly lede: string;
  readonly controls: React.ReactNode;
  readonly mapLabel: string;
  readonly frameNote: string;
}

/** One track: its settings, its map, and the stage that is open. */
export function TrackPage<C>({ track, order, ctx, stage, title, lede, controls, mapLabel, frameNote }: TrackPageProps<C>) {
  const selected = track.stages.find((s) => s.id === stage) ?? track.stages.find((s) => s.id === order[0])!;
  const index = order.indexOf(selected.id);
  const shapes = React.useMemo(() => new Map(track.stages.map((s) => [s.id, s.shape(ctx)])), [track, ctx]);
  const player = usePlayer(journeySeconds(track.journey));
  const now = journeyAt(track.journey, ctx, player.t);
  const detail = React.useRef<HTMLDivElement>(null);

  const open = (id: string, reveal: boolean) => {
    go(track.id, id);
    // Picking a box on the map should bring its explanation into view.
    if (reveal) window.requestAnimationFrame(() => detail.current?.scrollIntoView({ block: "start", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }));
  };

  return (
    <>
      <header className="page-head">
        <h1>{title}</h1>
        <p className="lede">{lede}</p>
      </header>
      <section className="panel map-panel" aria-label="Architecture map">
        <div className="map-bar">{controls}</div>
        <div className="map-scroll">
          <ArchitectureMap layout={track.layout} order={order} shapeOf={(id) => shapes.get(id) ?? ""} selected={selected.id} onSelect={(id) => open(id, true)} label={mapLabel} frameNote={frameNote} travellers={now?.travellers ?? []} />
        </div>
        <PlayerBar player={player} label="Follow the data">
          {now?.say ?? "Press Replay to follow the data through the map again."}
        </PlayerBar>
        <p className="map-hint">Each box is a stage: click one to open it below. The second line in a box is its size for the settings above, calculated, not measured.</p>
      </section>
      <div ref={detail} className="stage-anchor">
        <StageView stage={selected} ctx={ctx} index={index + 1} total={order.length} onStep={(delta) => open(order[index + delta]!, false)} />
      </div>
    </>
  );
}
