import * as React from "react";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import type { Exercise } from "../practice-files";
import { journeyAt, journeySeconds } from "../study/journey";
import { ArchitectureMap } from "../study/Map";
import { StageView, resolveCompute } from "../study/StageView";
import { go } from "../study/route";
import type { Track } from "../study/types";
import "../study/study.css";

/** What a lesson can do with the map beside it. */
export interface MapGuide {
  readonly selected: string;
  readonly open: (stage: string) => void;
  /** Send the data through the whole map once more. */
  readonly follow: () => void;
}

/** A button of a lesson that opens a stage on the map. */
export const openStage = (map: MapGuide, stage: string, label: string) => ({ label, run: () => map.open(stage), on: map.selected === stage });

export interface TrackPageProps<C> {
  readonly track: Track<C>;
  readonly order: readonly string[];
  readonly ctx: C;
  /** What follows the page in the address: one of the tabs, or a stage of the map. */
  readonly tab: string | null;
  readonly title: string;
  readonly lede: string;
  readonly controls: React.ReactNode;
  readonly mapLabel: string;
  readonly frameNote: string;
  readonly lesson: (map: MapGuide) => readonly LessonStep[];
  readonly code: { title: string; body: React.ReactNode };
  readonly exercise: Exercise;
  /** The stages whose questions belong to the whole model; the others are asked at their stage. */
  readonly practiceStages: readonly string[];
}

/** One track: its settings, its map, and the stage that is open; and the same tabs as every other page. */
export function TrackPage<C>({ track, order, ctx, tab, title, lede, controls, mapLabel, frameNote, lesson, code, exercise, practiceStages }: TrackPageProps<C>) {
  // On the Learn tab the address says "learn", so the open stage is kept here.
  const [taught, setTaught] = React.useState(order[0]!);
  const learn = tab === "learn";
  const selected = track.stages.find((s) => s.id === (learn ? taught : tab)) ?? track.stages.find((s) => s.id === order[0])!;
  const index = order.indexOf(selected.id);
  const shapes = React.useMemo(() => new Map(track.stages.map((s) => [s.id, s.shape(ctx)])), [track, ctx]);
  const player = usePlayer(journeySeconds(track.journey));
  const now = journeyAt(track.journey, ctx, player.t);
  const detail = React.useRef<HTMLDivElement>(null);

  const scroller = React.useRef<HTMLDivElement>(null);
  // On a narrow screen the map is wider than its frame: bring the open stage into view.
  React.useEffect(() => {
    const box = scroller.current;
    const node = box?.querySelector(".map-node[data-on]");
    if (!box || !node || box.scrollWidth <= box.clientWidth) return;
    const [a, b] = [box.getBoundingClientRect(), node.getBoundingClientRect()];
    box.scrollTo({ left: box.scrollLeft + b.left + b.width / 2 - a.left - a.width / 2, behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }, [selected.id, tab]);

  const open = (id: string, reveal: boolean) => {
    if (learn) setTaught(id);
    else go(track.id, id);
    // Picking a box on the map should bring its explanation into view.
    if (reveal) window.requestAnimationFrame(() => detail.current?.scrollIntoView({ block: "start", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }));
  };

  const general = practiceStages.map((id) => track.stages.find((s) => s.id === id)!);
  return (
    <VisualizerPage
      route={track.id}
      tab={tab}
      name={track.name}
      title={title}
      lede={lede}
      code={code}
      exercise={exercise}
      questions={general.flatMap((s) => s.questions)}
      compute={general.flatMap((s) => (s.compute ?? []).map((q) => resolveCompute(q, ctx)))}
    >
      {(learning) => (
        <div className="map-page" data-learning={learning ? "" : undefined}>
          {learning ? <Lesson label={`Lesson: ${track.name}`} steps={lesson({ selected: selected.id, open: (id) => open(id, false), follow: () => player.play(0) })} onClose={() => go(track.id)} /> : null}
          <section className="panel map-panel" aria-label="Architecture map">
            <div className="map-bar">{controls}</div>
            <div className="map-scroll" ref={scroller}>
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
        </div>
      )}
    </VisualizerPage>
  );
}
