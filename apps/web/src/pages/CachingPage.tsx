import * as React from "react";
import { CACHING, CELL, DATABASE_CAPACITY, READ, cacheTimes, hitRateNeeded, popularShare, simulateCache, type CacheDesign, type CacheResult, type CacheSample, type CacheTraffic, type CacheTrouble, type EvictPolicy, type RefreshMode } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { Pile, PlayerBar, pileUnit, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { CACHING_STAGE } from "../study/caching";
import { along } from "../study/journey";
import { go } from "../study/route";
import type { Point } from "../study/types";
import "./viz.css";
import "./caching.css";

const BARE: CacheDesign = { size: 300, evict: "lru", ttl: null, deleteOnWrite: false, refresh: "all" };
const TRAFFIC: CacheTraffic = { perSecond: 800, trouble: "all", seed: 1 };
const PLAY_SECONDS = 16;
const EVICT: Readonly<Record<EvictPolicy, string>> = { random: "Any item", lru: "Unused longest", lfu: "Used least", fading: "Used least lately" };
const EVICT_HINT: Readonly<Record<EvictPolicy, string>> = { random: "Random", lru: "LRU", lfu: "LFU", fading: "LFU with counts that fade" };
const REFRESH: Readonly<Record<RefreshMode, string>> = { all: "All ask", one: "One asks", old: "Serve old" };
const TROUBLES: readonly { value: CacheTrouble; label: string }[] = [
  { value: "none", label: "Nothing" },
  { value: "scan", label: "Nightly job" },
  { value: "shift", label: "New favourites" },
  { value: "restart", label: "Restart" },
  { value: "all", label: "Bad minute" },
];
const CAPACITY = Math.round(DATABASE_CAPACITY);
const END = CACHING.duration + CACHING.timeout;

const n = (x: number) => x.toLocaleString("en-US");
/** Never rounds a failure away: 99.99% stays below 100%. */
const pct = (x: number) => (x >= 1 ? "100%" : `${(Math.floor(x * 1000) / 10).toFixed(1)}%`);
/** For shares that should be small: never shown smaller than they are. */
const pctUp = (x: number) => (x === 0 ? "0%" : x < 0.001 ? "under 0.1%" : `${(x * 100).toFixed(1)}%`);
const ms = (s: number) => (s < CACHING.timeout ? `${Math.round(s * 1000)} ms` : `over ${CACHING.timeout} s`);
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const inside = (span: readonly [number, number] | null, t: number) => span !== null && t >= span[0] && t < span[1];

export function CachingPage({ tab }: { tab: string | null }) {
  const player = usePlayer(PLAY_SECONDS);
  const [design, setDesign] = React.useState<CacheDesign>(BARE);
  const [traffic, setTraffic] = React.useState<CacheTraffic>(TRAFFIC);
  // A changed setting shows its result at once; new trouble, new traffic and examples are played.
  const change = (patch: Partial<CacheDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const press = (patch: Partial<CacheTraffic>) => (setTraffic((t) => ({ ...t, ...patch })), patch.perSecond === undefined ? player.show(0, 1) : player.finish());
  const live = React.useDeferredValue(design);
  const liveTraffic = React.useDeferredValue(traffic);
  const result = React.useMemo(() => simulateCache(live, liveTraffic), [live, liveTraffic]);
  // The challenge always runs the same bad minute, whatever is on screen.
  const exam = React.useMemo(() => (same(liveTraffic, TRAFFIC) ? result : simulateCache(live, TRAFFIC)), [live, liveTraffic, result]);
  const clock = player.t < 1 ? player.t * END : null;
  const now = clock === null ? null : result.samples[Math.min(result.samples.length - 1, Math.floor(clock / CACHING.sample))]!;
  const preset = (label: string, trouble: CacheTrouble, d: Partial<CacheDesign>, perSecond = TRAFFIC.perSecond) => {
    const goal = { ...BARE, ...d };
    const load = { ...TRAFFIC, trouble, perSecond };
    return { label, run: () => (setDesign(goal), setTraffic(load), player.show(0, 1)), on: same(design, goal) && same(traffic, load) };
  };

  const goals = [
    { text: "99.9% get an answer in time", now: pct(exam.goodShare), ok: exam.goodShare >= 0.999 },
    { text: "at most 1% of answers are out of date", now: pctUp(exam.outdatedShare), ok: exam.outdatedShare <= 0.01 },
    { text: "all but the slowest 1% within 0.3 s", now: ms(exam.p99), ok: exam.p99 <= 0.3 },
    { text: "room for at most 300 items", now: n(live.size), ok: live.size <= 300 },
  ];
  const needed = hitRateNeeded(liveTraffic.perSecond, CAPACITY);

  const steps: LessonStep[] = [
    {
      title: "A small cache goes far",
      body: (
        <>
          <p>
            Readers ask for {n(TRAFFIC.perSecond)} items a second. The database can answer {CAPACITY}. Without help, almost everyone waits in vain.
          </p>
          <p>
            But reads are not spread evenly. The {BARE.size} most popular of {n(CACHING.items)} items take <b>{Math.round(popularShare(BARE.size, CACHING.items) * 100)}% of all reads</b>, so a cache with room for {BARE.size} can take most of the work away.
          </p>
        </>
      ),
      tries: [preset("No cache", "none", { size: 0 }), preset("100 items", "none", { size: 100 }), preset("300 items", "none", {}), preset("800 items", "none", { size: 800 })],
      watch: "Answers in time: 0.9%, 47.6%, 100% and 100%. Going from 300 to 800 items lifts the share answered from the cache only from 67.1% to 83.8%. More room buys less and less.",
    },
    {
      title: "What do you throw out?",
      body: (
        <>
          <p>
            A full cache must drop something for every new item. <b>Unused longest</b> (LRU) works well, until a nightly job reads a thousand old items once each. Every one of them pushes out a favourite.
          </p>
          <p>
            <b>Used least</b> (LFU) counts uses, so the job cannot hurt it. But when taste changes, yesterday’s favourites keep their high counts and block the new ones. Halving all counts every {CACHING.fadeEvery} seconds fixes that.
          </p>
        </>
      ),
      tries: [
        preset("Job, LRU", "scan", {}),
        preset("Job, LFU", "scan", { evict: "lfu" }),
        preset("New favourites, LFU", "shift", { evict: "lfu" }),
        preset("+ fading", "shift", { evict: "fading" }),
      ],
      watch: "The orange squares flood the cache under LRU, and only 69.9% of readers get an answer. LFU holds 100% through the job, but falls to 69.1% when the favourites change. With fading counts it is 100% again.",
    },
    {
      title: "When is a copy too old?",
      body: (
        <>
          <p>
            {CACHING.writes} items change every second, and a copy does not notice. A <b>lifetime</b> limits how old it can get. The shorter it is, the more often the database is asked again.
          </p>
          <p>
            Or let every change <b>delete the copy</b>. The next reader fetches the new value, and nothing else is fetched twice.
          </p>
        </>
      ),
      tries: [preset("Keep for ever", "none", {}), preset("20 s", "none", { ttl: 20 }), preset("5 s", "none", { ttl: 5 }), preset("Delete on change", "none", { deleteOnWrite: true })],
      watch: "Answers that are out of date: 9.3%, 3.8%, 1.0%, and 0% with deleting. It also needs fewer queries than either lifetime.",
    },
    {
      title: "The stampede",
      body: (
        <>
          <p>
            Now copies live for only 2 seconds. When a popular one runs out, every reader misses until the first answer is back, and <b>each of them sends the same query</b>. The queue grows, answers take longer, and so more readers miss.
          </p>
          <p>
            Let <b>one ask</b> while the others wait for its answer. Or <b>serve the old copy</b> while one asks, so that nobody waits.
          </p>
        </>
      ),
      tries: [preset("All ask", "none", { ttl: 2 }), preset("One asks", "none", { ttl: 2, refresh: "one" }), preset("Serve old", "none", { ttl: 2, refresh: "old" })],
      watch: "At the worst moment, 1,588 queries for one item are on their way, and only 47.9% of readers get an answer. With one query per item it is 100%. Serving old copies raises the share answered from the cache from 62.9% to 67.1%.",
    },
    {
      title: "The empty cache",
      body: (
        <>
          <p>
            Traffic has grown to 1,100 reads a second, and all is well: the cache hides it. Then the cache restarts, empty. All at once the database meets <b>the full traffic, almost four times what it can do</b>.
          </p>
          <p>One query per item helps here too. A few hundred queries refill the popular part, however many people are waiting.</p>
        </>
      ),
      tries: [preset("No restart", "none", { evict: "fading" }, 1100), preset("Restart", "restart", { evict: "fading" }, 1100), preset("+ one asks", "restart", { evict: "fading", refresh: "one" }, 1100)],
      watch: "100% before, 92.5% with the restart, and 100% again when one asks for all.",
    },
  ];

  return (
    <VisualizerPage
      route="caching"
      tab={tab}
      name="Caching"
      title="Keep the right things, for the right time."
      lede="A small cache protects a slow database. Choose what it throws out, how old a copy may get, and who asks for a new one, then see if it survives a bad minute."
      code={{
        title: "A cache in parts, in plain Python",
        body: (
          <>
            <code>Cache</code> drops what was not used lately and <code>FadingCache</code> what is used least, <code>read</code> and <code>write</code> keep copies in step with the source, <code>OneFetch</code> lets one thread ask for all, and <code>hit_rate_needed</code> says how much the cache must catch. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.caching}
      questions={CACHING_STAGE.questions}
      compute={CACHING_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Trouble and design">
              <div className="ctl" role="group" aria-label="What happens">
                <div className="ctl-head">
                  <span>What happens</span>
                </div>
                <div className="tries">
                  {TROUBLES.map((t) => (
                    <button key={t.value} type="button" className="try" aria-pressed={traffic.trouble === t.value} onClick={() => press({ trouble: t.value })}>
                      {t.label}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Reads per second" value={traffic.perSecond} min={100} max={1600} step={50} onChange={(perSecond) => press({ perSecond })} />
              <Slider label="Room in the cache" value={design.size} min={0} max={800} step={20} display={`${design.size} items`} onChange={(size) => change({ size })} />
              <div className="ctl" role="group" aria-label="When full, throw out">
                <div className="ctl-head">
                  <span>When full, throw out</span>
                </div>
                <div className="tries">
                  {(Object.keys(EVICT) as EvictPolicy[]).map((evict) => (
                    <button key={evict} type="button" className="try" title={EVICT_HINT[evict]} aria-pressed={design.evict === evict} onClick={() => change({ evict })}>
                      {EVICT[evict]}
                    </button>
                  ))}
                </div>
              </div>
              <Segmented
                label="A copy lives for"
                value={design.ttl ?? 0}
                options={[
                  { value: 2, label: "2 s" },
                  { value: 5, label: "5 s" },
                  { value: 20, label: "20 s" },
                  { value: 0, label: "Ever" },
                ]}
                onChange={(ttl) => change({ ttl: ttl || null })}
              />
              <Segmented label="When a copy is missing" value={design.refresh} options={(Object.keys(REFRESH) as RefreshMode[]).map((value) => ({ value, label: REFRESH[value] }))} onChange={(refresh) => change({ refresh })} />
              <div className="tries">
                <button type="button" className="try" aria-pressed={design.deleteOnWrite} onClick={() => change({ deleteOnWrite: !design.deleteOnWrite })}>
                  Delete on change
                </button>
              </div>
              <div className="tries">
                <button type="button" className="try" onClick={() => press({ seed: traffic.seed + 1 })}>
                  New traffic
                </button>
                <button type="button" className="try" onClick={() => (setDesign(BARE), setTraffic(TRAFFIC), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The cache under load">
              <PlayerBar player={player} label="Send the reads">
                <b>{Math.floor(clock ?? END)} s</b> of {END} s ·{" "}
                {now === null ? (
                  <>
                    <b>{n(result.reads - result.good)}</b> of {n(result.reads)} readers gave up
                  </>
                ) : (
                  <>
                    <b>{n(now.good)}</b> answered, <b>{n(now.failed)}</b> gave up
                  </>
                )}
              </PlayerBar>
              <Diagram design={live} traffic={liveTraffic} result={result} now={now} clock={clock} />
              <LoadChart result={result} traffic={liveTraffic} clock={clock} />
              <dl className="viz-stats">
                <div data-status={result.goodShare < 0.95 ? "bad" : undefined}>
                  <dt>Answered in time</dt>
                  <dd>
                    {pct(result.goodShare)}
                    <small>{n(result.reads - result.good)} readers gave up</small>
                  </dd>
                </div>
                <div>
                  <dt>From the cache</dt>
                  <dd>
                    {pct(result.hitShare)}
                    <small>{n(result.queries)} queries to the database</small>
                  </dd>
                </div>
                <div>
                  <dt>Out of date</dt>
                  <dd>
                    {pctUp(result.outdatedShare)}
                    <small>of answers miss a change</small>
                  </dd>
                </div>
                <div>
                  <dt>Slowest 1%</dt>
                  <dd>
                    {ms(result.p99)}
                    <small>{result.p99 < CACHING.timeout ? "or more" : "they gave up"}</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: caching" steps={steps} onClose={() => go("caching")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="cache-goals">
              <h2 id="cache-goals">
                Survive the bad minute: {goals.filter((g) => g.ok).length} of {goals.length} goals met
              </h2>
              <ul className="goals">
                {goals.map((g) => (
                  <li key={g.text} data-ok={g.ok ? "" : undefined}>
                    <span aria-label={g.ok ? "met" : "not met"}>{g.ok ? "✓" : "✗"}</span>
                    {g.text}
                    <b>{g.now}</b>
                  </li>
                ))}
              </ul>
              <p className="viz-axis-text">Your design is always tested on the bad minute at {TRAFFIC.perSecond} reads a second, whatever is playing above. Once it passes, add a lifetime too, in case a delete gets lost. How short can it be?</p>
            </section>
            <section className="panel" aria-labelledby="cache-paper">
              <h2 id="cache-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <SizeChart size={design.size} hit={result.hitShare} needed={needed} onSize={(size) => change({ size })} />
              <dl className="viz-facts">
                <dt>database</dt>
                <dd>
                  {CACHING.connections} queries at once ÷ {CACHING.query} s each = <b>{CAPACITY} a second</b>
                </dd>
                <dt>needed</dt>
                <dd>
                  1 − {CAPACITY} ÷ {n(liveTraffic.perSecond)} = {needed > 0 ? <b>{(needed * 100).toFixed(1)}% from the cache</b> : <b>no cache needed</b>}
                </dd>
                <dt>assumed</dt>
                <dd>The item at rank r is read 1/r as often as the first. All times and rates are round numbers, not measurements. Readers give up after {CACHING.timeout} s, and the database does not notice when they do.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Readers, the cache with everything in it, and the database ──────── */

const H = 292;
const CACHE = { x: 196, y: 0, w: 262, h: H };
const GRID = { x: 210, y: 56, w: 234, h: 188 };
const DB = { x: 566, y: 24, w: 196, h: 244 };
/** Wires: reads go right along the upper line and come back along the lower one. */
const OUT = 118;
const BACK = 174;
const CELL_KINDS = [
  { kind: "empty", cell: CELL.empty },
  { kind: "popular", cell: CELL.popular },
  { kind: "other", cell: CELL.other },
  { kind: "once", cell: CELL.once },
] as const;

const countOf = (cells: Uint8Array, kind: number) => cells.reduce((sum, c) => sum + (c === kind ? 1 : 0), 0);

/** One square per place in the cache. Four paths instead of up to 800 elements. */
const Cells = React.memo(function Cells({ cells }: { cells: Uint8Array }) {
  if (cells.length === 0) return null;
  let columns = 1;
  while (Math.ceil(cells.length / columns) * (GRID.w / columns) > GRID.h) columns++;
  const pitch = Math.min(18, GRID.w / columns);
  columns = Math.floor(GRID.w / pitch + 1e-9);
  const side = pitch - (pitch > 10 ? 2 : 1.4);
  const paths = ["", "", "", ""];
  cells.forEach((c, i) => (paths[c] += `M${(GRID.x + (i % columns) * pitch).toFixed(1)} ${(GRID.y + Math.floor(i / columns) * pitch).toFixed(1)}h${side.toFixed(1)}v${side.toFixed(1)}h${(-side).toFixed(1)}z`));
  return (
    <>
      {CELL_KINDS.map(({ kind, cell }) => (
        <path key={kind} className="cache-cell" data-kind={kind} d={paths[cell]} />
      ))}
    </>
  );
});

function Diagram({ design, traffic, result, now, clock }: { design: CacheDesign; traffic: CacheTraffic; result: CacheResult; now: CacheSample | null; clock: number | null }) {
  const tip = useTooltip();
  const times = cacheTimes(traffic.trouble);
  const job = clock !== null && inside(times.scan, clock);
  const peak = React.useMemo(() => result.samples.reduce((most, s) => Math.max(most, s.waiting), 0), [result]);
  const unit = pileUnit(peak, 21 * 8);
  const waiting = now ? now.waiting : peak;
  const working = now ? now.working : peak ? CACHING.connections : 0;
  const cells = (now ?? result.samples.at(-1)!).cells;
  const popular = countOf(cells, CELL.popular);
  const once = countOf(cells, CELL.once);
  // About ten dots a second on screen, whatever the traffic. An odd step keeps them from following any pattern.
  const every = Math.max(1, Math.round((traffic.perSecond * END) / PLAY_SECONDS / 14)) | 1;
  const speed = END / PLAY_SECONDS;
  const [leg, turn] = [0.55 * speed, 0.75 * speed];
  const dots: { key: string; at: Point; kind: "asking" | "hit" | "miss" }[] = [];
  if (clock !== null) {
    for (let i = 0; i < result.start.length; i += every) {
      const age = clock - result.start[i]!;
      if (age < 0) break;
      const hit = result.how[i]! <= READ.old;
      if (age < leg) dots.push({ key: `${i}`, at: along([[112, OUT], [CACHE.x, OUT]], age / leg), kind: "asking" });
      else if (hit && age < 2 * leg) dots.push({ key: `${i}`, at: along([[CACHE.x, BACK], [112, BACK]], age / leg - 1), kind: "hit" });
      else if (result.how[i] === READ.query && age < leg + turn) dots.push({ key: `${i}`, at: along([[CACHE.x + CACHE.w, OUT], [DB.x, OUT]], (age - leg) / turn), kind: "miss" });
      // The answer comes back when the query is done; readers who gave up get nothing.
      const back = clock - Math.max(result.end[i]!, result.start[i]! + leg + turn);
      if (!hit && result.end[i]! - result.start[i]! <= CACHING.timeout) {
        if (back >= 0 && back < turn && result.how[i] === READ.query) dots.push({ key: `${i}b`, at: along([[DB.x, BACK], [CACHE.x + CACHE.w, BACK]], back / turn), kind: "miss" });
        else if (back >= turn && back < turn + leg) dots.push({ key: `${i}b`, at: along([[CACHE.x, BACK], [112, BACK]], (back - turn) / leg), kind: "miss" });
      }
    }
    if (times.scan) for (let t = times.scan[0]; t < times.scan[1]; t += 0.6) {
      const age = clock - t;
      if (age >= 0 && age < leg) dots.push({ key: `j${t}`, at: along([[112, 236], [CACHE.x, 236]], age / leg), kind: "miss" });
      else if (age >= leg && age < leg + turn) dots.push({ key: `j${t}`, at: along([[CACHE.x + CACHE.w, OUT], [DB.x, OUT]], (age - leg) / turn), kind: "miss" });
    }
  }
  const holding = `${n(popular)} of the ${n(design.size)} most-read items`;
  const notes = [design.ttl === null ? "copies live for ever" : `copies live ${design.ttl} s`, design.deleteOnWrite ? "deleted on change" : "changes go unnoticed"];
  const state = now && times.restart !== null && clock! >= times.restart && clock! < times.restart + 3 ? "restarted, empty" : null;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The cache under load <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-cache="popular">among the {design.size ? n(design.size) : ""} most read right now</li>
        <li data-cache="other">another item</li>
        <li data-cache="once">read once by the job</li>
        <li data-cache="empty">empty</li>
      </ul>
      <svg
        viewBox={`-2 -2 766 ${H + 4}`}
        role="img"
        aria-label={`${n(traffic.perSecond)} reads a second go to a cache with room for ${design.size} items. ${now ? "Now" : "At the end"} it holds ${holding}${once ? ` and ${once} read once by the job` : ""}. The database works on ${CACHING.connections} queries at once. ${now ? `${n(waiting)} are waiting` : `At the worst moment ${n(peak)} were waiting`}.`}
      >
        <path className="ah-wire" d={`M112 ${OUT} H${CACHE.x} M112 ${BACK} H${CACHE.x} M${CACHE.x + CACHE.w} ${OUT} H${DB.x} M${CACHE.x + CACHE.w} ${BACK} H${DB.x}`} />
        <path className="ah-wire" data-off={job ? undefined : ""} d={`M112 236 H${CACHE.x}`} />
        {dots.map((d) => (
          <circle key={d.key} className="lane-dot" data-kind={d.kind === "asking" ? "neutral" : undefined} data-small={d.kind === "miss" ? "" : undefined} cx={d.at[0]} cy={d.at[1]} r={3.5} />
        ))}
        <text className="ah-note" x={(CACHE.x + CACHE.w + DB.x) / 2} y={OUT - 10} textAnchor="middle">
          missing
        </text>
        <g className="ah-part">
          <rect x={0} y={100} width={112} height={92} />
          <text className="ah-name" x={12} y={125}>
            Readers
          </text>
          <text className="ah-value" x={12} y={150}>
            {n(traffic.perSecond)}
          </text>
          <text className="ah-note" x={12} y={171}>
            a second
          </text>
        </g>
        <g className="ah-part" data-off={job ? undefined : ""}>
          <rect x={0} y={208} width={112} height={56} />
          <text className="ah-name" x={12} y={231}>
            Nightly job
          </text>
          <text className="ah-note" x={12} y={251}>
            {job ? `${CACHING.scanRate} a second` : "not running"}
          </text>
        </g>
        <g className="ah-part">
          <rect x={CACHE.x} y={CACHE.y} width={CACHE.w} height={CACHE.h} />
          <text className="ah-name" x={GRID.x} y={22}>
            Cache
          </text>
          <text className="ah-value" x={GRID.x} y={43}>
            {state ?? (design.size ? `${n(popular)} of the top ${n(design.size)} are here` : "no room at all")}
          </text>
          {notes.map((note, i) => (
            <text key={note} className="ah-note" x={GRID.x} y={H - 27 + i * 17}>
              {note}
            </text>
          ))}
        </g>
        <g onPointerMove={tip.show(`${holding}, ${n(countOf(cells, CELL.other))} others, ${n(once)} read once by the job, ${n(countOf(cells, CELL.empty))} empty`)} onPointerLeave={tip.hide}>
          <Cells cells={cells} />
          <rect className="chart-hit" x={GRID.x} y={GRID.y} width={GRID.w} height={GRID.h} />
        </g>
        <g className="ah-part" data-bad={waiting > CAPACITY * CACHING.timeout ? "" : undefined}>
          <rect x={DB.x} y={DB.y} width={DB.w} height={DB.h} />
          <text className="ah-name" x={DB.x + 14} y={DB.y + 23}>
            Database
          </text>
          <text className="ah-note" x={DB.x + 14} y={DB.y + 43}>
            at most {CAPACITY} a second
          </text>
          <g>
            {Array.from({ length: CACHING.connections }, (_, k) => (
              <rect key={k} className={k < working ? "gpu-fill" : "gpu-cell"} x={DB.x + 14 + k * 11.4} y={DB.y + 56} width={8.4} height={12} />
            ))}
          </g>
          <Pile x={DB.x + 14} y={DB.y + 82} columns={21} rows={8} count={waiting} unit={unit} bad={waiting > CAPACITY * CACHING.timeout} />
          <text className="ah-value" x={DB.x + 14} y={DB.y + 176}>
            {n(waiting)} waiting
          </text>
          <text className="ah-note" x={DB.x + 14} y={DB.y + 197}>
            {now ? `${(waiting / CAPACITY).toFixed(1)} s for a new query` : "at the worst moment"}
          </text>
          <text className="ah-note" x={DB.x + 14} y={DB.y + 226}>
            {result.worstPile > 1 ? `up to ${n(result.worstPile)} for one item` : "never two for one item"}
          </text>
        </g>
      </svg>
      {tip.node}
      <p className="viz-axis-text" data-steady="">
        Grey dots are reads. Blue dots are answers from the cache, orange ones need the database. A small square there is {unit === 1 ? "1 query" : `${n(unit)} queries`} waiting; red means a new one would wait longer than readers do.
      </p>
    </div>
  );
}

/* ── What the database is asked, and what readers get ────────────────── */

function LoadChart({ result, traffic, clock }: { result: CacheResult; traffic: CacheTraffic; clock: number | null }) {
  const tip = useTooltip();
  const W = 760;
  const HEIGHT = 200;
  const M = { left: 46, right: 20, top: 22, bottom: 34 };
  const perSecond = Math.round(1 / CACHING.sample);
  const bins = React.useMemo(() => {
    const at = (second: number) => result.samples[Math.min(result.samples.length - 1, second * perSecond)]!;
    return Array.from({ length: END }, (_, s) => ({ asked: at(s + 1).queries - at(s).queries, good: at(s + 1).good - at(s).good }));
  }, [result, perSecond]);
  const most = Math.max(CAPACITY, ...bins.map((b) => Math.max(b.asked, b.good)));
  const step = [50, 100, 200, 500].find((v) => most / v <= 4) ?? 1000;
  const top = Math.ceil(most / step) * step;
  const x = (t: number) => M.left + (t / END) * (W - M.left - M.right);
  const y = (v: number) => HEIGHT - M.bottom - (v / top) * (HEIGHT - M.top - M.bottom);
  // No reads arrive in the last second, so the lines stop before it.
  const line = (key: "asked" | "good") => bins.slice(0, CACHING.duration).map((b, s) => `${s ? "L" : "M"}${x(s + 0.5).toFixed(1)} ${y(b[key]).toFixed(1)}`).join(" ");
  const times = cacheTimes(traffic.trouble);
  const marks = [
    { t: times.shift, name: "new favourites" },
    { t: times.restart, name: "restart" },
  ].flatMap((m) => (m.t === null ? [] : [{ t: m.t, name: m.name }]));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Queries in, answers out</h2>
      <ul className="viz-legend">
        <li data-key="kv">sent to the database each second</li>
        <li data-key="weights">readers answered each second</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${HEIGHT}`} role="img" aria-label={`Queries and answers each second. ${n(result.queries)} queries for ${n(result.reads)} reads, of which ${n(result.good)} were answered in time.`}>
        {times.scan ? (
          <g>
            <rect className="ss-spike" x={x(times.scan[0])} y={M.top} width={x(times.scan[1]) - x(times.scan[0])} height={HEIGHT - M.top - M.bottom} />
            <text className="chart-ref-text" x={x(times.scan[0])} y={M.top - 7}>
              nightly job
            </text>
          </g>
        ) : null}
        {marks.map((m) => (
          <g key={m.name}>
            <path className="chart-cross" d={`M${x(m.t)} ${M.top} V${HEIGHT - M.bottom}`} />
            <text className="chart-ref-text" x={x(m.t)} y={M.top - 7}>
              {m.name}
            </text>
          </g>
        ))}
        {Array.from({ length: top / step + 1 }, (_, i) => i * step).map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {n(v)}
            </text>
          </g>
        ))}
        {Array.from({ length: Math.floor(END / 10) + 1 }, (_, i) => i * 10).map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={HEIGHT - M.bottom + 17} textAnchor="middle">
            {t} s
          </text>
        ))}
        <path className="chart-ref" d={`M${M.left} ${y(CAPACITY)} H${W - M.right}`} />
        <clipPath id="cache-past">
          <rect x={0} y={0} width={clock === null ? W : x(clock)} height={HEIGHT} />
        </clipPath>
        <g clipPath="url(#cache-past)">
          <path className="chart-line" d={line("asked")} />
          <path className="chart-line" data-series="1" d={line("good")} />
        </g>
        <text className="chart-ref-text" x={M.left + 5} y={y(CAPACITY) - 5} style={{ paintOrder: "stroke", stroke: "var(--anatomy-card)", strokeWidth: 4 }}>
          most it can do
        </text>
        {clock === null ? null : <path className="playhead" d={`M${x(clock)} ${M.top} V${HEIGHT - M.bottom}`} />}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={HEIGHT - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const s = Math.min(bins.length - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * END)));
            tip.show(`${s} to ${s + 1} s: ${n(bins[s]!.asked)} queries sent, ${n(bins[s]!.good)} readers answered`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}

/* ── What more room buys ─────────────────────────────────────────────── */

const CURVE = Array.from({ length: 41 }, (_, i) => ({ size: i * 20, share: popularShare(i * 20, CACHING.items) }));

function SizeChart({ size, hit, needed, onSize }: { size: number; hit: number; needed: number; onSize: (size: number) => void }) {
  const tip = useTooltip();
  const W = 520;
  const HEIGHT = 190;
  const M = { left: 44, right: 14, top: 12, bottom: 36 };
  const x = (s: number) => M.left + (s / 800) * (W - M.left - M.right);
  const y = (v: number) => HEIGHT - M.bottom - v * (HEIGHT - M.top - M.bottom);
  const at = (e: React.PointerEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)) * 40);
  };
  return (
    <div ref={tip.hostRef} style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${HEIGHT}`} style={{ display: "block", width: "100%" }} role="img" aria-label={`Share of reads a cache of each size can answer at best. Yours has room for ${size} items: at best ${pct(popularShare(size, CACHING.items))}, here ${pct(hit)}. The database needs ${pct(needed)}.`}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v * 100}%
            </text>
          </g>
        ))}
        {[0, 200, 400, 600, 800].map((s) => (
          <text key={s} className="chart-tick" x={x(s)} y={HEIGHT - M.bottom + 16} textAnchor={s === 800 ? "end" : "middle"}>
            {s === 800 ? "800 items" : s}
          </text>
        ))}
        <path className="chart-line" data-series="1" d={CURVE.map((c, i) => `${i ? "L" : "M"}${x(c.size).toFixed(1)} ${y(c.share).toFixed(1)}`).join(" ")} />
        <text className="chart-ref-text" x={x(790)} y={y(0.93)} textAnchor="end">
          the best any cache can do
        </text>
        {needed > 0 ? (
          <>
            <path className="chart-ref" d={`M${M.left} ${y(needed)} H${W - M.right}`} />
            <text className="chart-ref-text" x={x(790)} y={y(needed) + 14} textAnchor="end">
              needed: {(needed * 100).toFixed(1)}%
            </text>
          </>
        ) : null}
        <path className="chart-cross" d={`M${x(size)} ${y(0)} V${y(popularShare(size, CACHING.items))}`} />
        <circle className="chart-dot" cx={x(size)} cy={y(hit)} r={5} />
        <text className="chart-here" x={x(size) + (size > 560 ? -10 : 10)} y={y(hit) + 18} textAnchor={size > 560 ? "end" : "start"}>
          yours: {pct(hit)}
        </text>
        <rect
          className="chart-hit cache-pick"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={HEIGHT - M.top - M.bottom}
          onPointerDown={(e) => (e.currentTarget.setPointerCapture(e.pointerId), onSize(CURVE[at(e)]!.size))}
          onPointerMove={(e) => {
            const c = CURVE[at(e)]!;
            if (e.buttons & 1) onSize(c.size);
            tip.show(`${n(c.size)} items: at best ${pct(c.share)} of reads`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}
