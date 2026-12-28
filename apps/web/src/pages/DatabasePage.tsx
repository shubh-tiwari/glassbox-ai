import * as React from "react";
import { DB, dbAskAll, dbCopiesNeeded, dbMachineLoad, dbModuloShard, dbRing, simulateDatabase, type DbDesign, type DbKey, type DbMove, type DbResult, type DbSample, type DbTraffic, type DbTrouble } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, pileUnit, useEased, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { DATABASE_STAGE } from "../study/database";
import { along } from "../study/journey";
import { go } from "../study/route";
import type { Point } from "../study/types";
import "./viz.css";
import "./database.css";

const ONE: DbDesign = { index: true, shards: 1, copies: 1, key: "customer", own: "any", saved: "leader" };
const OPENING: DbDesign = { ...ONE, index: false, copies: 2 };
const TRAFFIC: DbTraffic = { reads: 100, writes: 80, trouble: "all", seed: 1 };
const PLAY_SECONDS = 18;
const MOST_MACHINES = 8;
const TROUBLES: readonly { value: DbTrouble; label: string }[] = [
  { value: "none", label: "Nothing" },
  { value: "big", label: "A big customer" },
  { value: "crash", label: "A leader dies" },
  { value: "all", label: "Both" },
];
const KEYS: readonly { value: DbKey; label: string }[] = [
  { value: "customer", label: "Customer" },
  { value: "spread", label: "Customer, big one split" },
  { value: "order", label: "Order number" },
  { value: "date", label: "Date" },
];
const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number) => `${Math.round(x * 100)}%`;
/** Never rounds a failure away. */
const share = (x: number) => (x >= 1 ? "100%" : `${(Math.floor(x * 1000) / 10).toFixed(1)}%`);
const time = (s: number) => (!Number.isFinite(s) ? `over ${DB.timeout} s` : s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(2)} s`);
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const machines = (x: number) => `${n(x)} ${x === 1 ? "machine" : "machines"}`;

export function DatabasePage({ tab }: { tab: string | null }) {
  const player = usePlayer(PLAY_SECONDS);
  const [design, setDesign] = React.useState<DbDesign>(OPENING);
  const [traffic, setTraffic] = React.useState<DbTraffic>(TRAFFIC);
  // A changed setting shows its result at once; new trouble, new requests and examples are played.
  const change = (patch: Partial<DbDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const load = (patch: Partial<DbTraffic>) => (player.finish(), setTraffic((t) => ({ ...t, ...patch })));
  const press = (patch: Partial<DbTraffic>) => (setTraffic((t) => ({ ...t, ...patch })), player.show(0, 1));
  const live = React.useDeferredValue(design);
  const liveTraffic = React.useDeferredValue(traffic);
  const result = React.useMemo(() => simulateDatabase(live, liveTraffic), [live, liveTraffic]);
  // The challenge always runs the same traffic, whatever is on screen.
  const exam = React.useMemo(() => (same(liveTraffic, TRAFFIC) ? result : simulateDatabase(live, TRAFFIC)), [live, liveTraffic, result]);
  const end = (result.samples.length - 1) * DB.sample;
  const clock = player.t < 1 ? player.t * end : null;
  const now = clock === null ? null : result.samples[Math.min(result.samples.length - 1, Math.floor(clock / DB.sample))]!;
  const preset = (label: string, reads: number, writes: number, d: Partial<DbDesign> = {}, trouble: DbTrouble = "none") => {
    const goal = { ...ONE, ...d };
    const next = { reads, writes, trouble, seed: 1 };
    return { label, run: () => (setDesign(goal), setTraffic(next), player.show(0, 1)), on: same(design, goal) && same(traffic, next) };
  };
  const total = result.requests.length;
  const size = live.shards * live.copies;

  const goals = [
    { text: `everybody gets an answer within ${DB.timeout} s`, now: exam.late ? `${n(exam.late)} gave up` : "all", ok: exam.late === 0 },
    { text: "nobody misses what they just saved", now: exam.stale ? `${n(exam.stale)} did` : "nobody", ok: exam.stale === 0 },
    { text: "nothing that was saved gets lost", now: exam.lost ? `${n(exam.lost)} lost` : "none lost", ok: exam.lost === 0 },
    { text: `at most ${MOST_MACHINES} machines`, now: String(size), ok: size <= MOST_MACHINES },
  ];

  const big = liveTraffic.trouble === "big" || liveTraffic.trouble === "all";
  const readTime = live.index ? DB.read : Math.max(DB.read, DB.scan / live.shards);
  const writeTime = DB.write + (live.index ? DB.index : 0);
  const askAll = live.shards > 1 ? dbAskAll(live.key, big) : 0;
  const paper = { reads: liveTraffic.reads, writes: liveTraffic.writes, shards: live.shards, readTime, writeTime, askAll };
  const writing = dbMachineLoad({ ...paper, reads: 0, copies: 1 });
  const reading = dbMachineLoad({ ...paper, writes: 0, copies: live.copies });
  const needed = dbCopiesNeeded({ ...paper, target: 0.7 });
  const asked = 1 + askAll * (live.shards - 1);

  const steps: LessonStep[] = [
    {
      title: "First, stop reading everything",
      body: (
        <>
          <p>A shop keeps its orders on one machine. Without an index, a question about one customer has to look at every row. That takes {DB.scan * 1000} ms.</p>
          <p>
            An <b>index</b> is a sorted list that says where each customer's rows are, so the same read takes {DB.read * 1000} ms. The price: every write must update the list too, {(DB.write + DB.index) * 1000} ms instead of {DB.write * 1000}.
          </p>
        </>
      ),
      tries: [preset("No index", 30, 10, { index: false }), preset("With an index", 30, 10)],
      watch: "30 reads and 10 writes a second. Without the index, 413 of 483 people give up. With it nobody does, and the slowest 1% take 58 ms or more.",
    },
    {
      title: "Copies help reads, not writes",
      body: (
        <>
          <p>
            One machine, the <b>leader</b>, takes all writes and sends each change to its <b>copies</b>. Any of them can answer a read. So twice the machines, twice the reads.
          </p>
          <p>But every copy must repeat every write. The pale part of each bar is that repeated work. If writes fill the leader, they fill all the copies as well.</p>
        </>
      ),
      tries: [preset("Many reads, 1 machine", 160, 10), preset("2 machines", 160, 10, { copies: 2 }), preset("Many writes, 1 machine", 40, 80), preset("4 machines", 40, 80, { copies: 4 })],
      watch: "160 reads a second: 1,240 people give up with one machine, none with two. 80 writes a second: even four machines leave 490 of 1,414 without an answer.",
    },
    {
      title: "Copies are always a bit late",
      body: (
        <>
          <p>A change needs {DB.ship} s to reach the copies. Someone who saves and looks again may ask a copy that does not have it yet. Fix: let people read from the leader for a moment after they saved something.</p>
          <p>
            At {DB.crash} s the leader dies, and a copy takes over a second later. What was still on its way is gone, though people were told “saved”. Fix: say “saved” only once <b>a copy has it too</b>. Every write then takes {DB.ship} s longer.
          </p>
        </>
      ),
      tries: [
        preset("Read anywhere", 60, 20, { copies: 3 }),
        preset("Own changes: leader", 60, 20, { copies: 3, own: "leader" }),
        preset("Leader dies", 60, 20, { copies: 3, own: "leader" }, "crash"),
        preset("Leader dies, a copy has it", 60, 20, { copies: 3, own: "leader", saved: "copy" }, "crash"),
      ],
      watch: "Read anywhere: 62 of 239 people miss what they just saved. From the leader: nobody. When the leader dies, 7 saved orders are lost. If a copy had to have them first: none.",
    },
    {
      title: "Shards split the writes",
      body: (
        <>
          <p>
            Now cut the data into <b>shards</b>, each with its own leader. A write goes to one shard only. The <b>shard key</b> decides which.
          </p>
          <p>
            By <b>date</b>, all new orders go to the last shard, and it is as if there were only one. By <b>order number</b>, writes spread evenly, but one customer's orders are everywhere, so each read asks all shards and waits for the slowest. By{" "}
            <b>customer</b>, both go to one place.
          </p>
        </>
      ),
      tries: [preset("1 shard", 100, 80), preset("By date", 100, 80, { shards: 4, key: "date" }), preset("By order number", 100, 80, { shards: 4, key: "order" }), preset("By customer", 100, 80, { shards: 4 })],
      watch: "Of 2,169 people, 1,826 give up with one shard, and just as many with four by date. By order number it is 1,155. By customer, nobody.",
    },
    {
      title: "One big customer, and a fifth shard",
      body: (
        <>
          <p>
            One customer makes 30% of all requests. Their shard runs hot while the others rest. Split only that customer over all shards: their reads get dearer, everybody else stays in one place.
          </p>
          <p>
            Later you need another shard. If the shard is the <b>remainder</b> of a division, nearly everyone moves. On a <b>ring</b>, only the new shard's customers do. Try it in “Add a shard” below.
          </p>
        </>
      ),
      tries: [preset("By customer", 100, 80, { shards: 4 }, "big"), preset("Big one split", 100, 80, { shards: 4, key: "spread" }, "big")],
      watch: "By customer, one shard gets 48% of the writes and 357 people give up. Split, it is 28% and nobody does. A fifth shard moves 398 of 500 customers with the remainder, and 102 with the ring.",
    },
  ];

  return (
    <VisualizerPage
      route="database-scaling"
      tab={tab}
      name="Database scaling"
      title="Outgrow one machine, and lose nothing."
      lede="A shop's database gets more reads and writes than one machine can take. Add an index, copies and shards. Each one solves a problem and brings a new one."
      code={{
        title: "Copies, shards and a ring, in plain Python",
        body: (
          <>
            <code>Group</code> is a leader with its copies: it writes, catches up, reads and fails over. <code>Ring</code> decides the shard, <code>newest</code> asks all of them, and <code>copies_needed</code> does the sum. This is the reference
            answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.databaseScaling}
      questions={DATABASE_STAGE.questions}
      compute={DATABASE_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Traffic and design">
              <div className="ctl" role="group" aria-label="What goes wrong">
                <div className="ctl-head">
                  <span>What goes wrong</span>
                </div>
                <div className="tries">
                  {TROUBLES.map((f) => (
                    <button key={f.value} type="button" className="try" aria-pressed={traffic.trouble === f.value} onClick={() => press({ trouble: f.value })}>
                      {f.label}
                    </button>
                  ))}
                </div>
              </div>
              <Slider label="Reads per second" value={traffic.reads} min={10} max={200} step={10} onChange={(reads) => load({ reads })} />
              <Slider label="Writes per second" value={traffic.writes} min={10} max={120} step={10} onChange={(writes) => load({ writes })} />
              <Segmented
                label="A read looks at"
                value={design.index ? 1 : 0}
                options={[
                  { value: 0, label: "Every row" },
                  { value: 1, label: "The index" },
                ]}
                onChange={(index) => change({ index: index === 1 })}
              />
              <Segmented label="Shards" value={design.shards} options={[1, 2, 3, 4].map((value) => ({ value, label: String(value) }))} onChange={(shards) => change({ shards })} />
              <Segmented label="Machines per shard" value={design.copies} options={[1, 2, 3, 4].map((value) => ({ value, label: String(value) }))} onChange={(copies) => change({ copies })} />
              <div className="ctl" role="group" aria-label="Shard by">
                <div className="ctl-head">
                  <span>Shard by</span>
                </div>
                <div className="tries">
                  {KEYS.map((k) => (
                    <button key={k.value} type="button" className="try" aria-pressed={design.key === k.value} disabled={design.shards === 1} onClick={() => change({ key: k.value })}>
                      {k.label}
                    </button>
                  ))}
                </div>
              </div>
              <Segmented
                label="After saving, read from"
                value={design.own}
                options={[
                  { value: "any" as const, label: "Any machine", disabled: design.copies === 1 },
                  { value: "leader" as const, label: "The leader", disabled: design.copies === 1 },
                ]}
                onChange={(own) => change({ own })}
              />
              <Segmented
                label="Say “saved” when"
                value={design.saved}
                options={[
                  { value: "leader" as const, label: "Leader has it", disabled: design.copies === 1 },
                  { value: "copy" as const, label: "A copy too", disabled: design.copies === 1 },
                ]}
                onChange={(saved) => change({ saved })}
              />
              <div className="tries">
                <button type="button" className="try" onClick={() => press({ seed: traffic.seed + 1 })}>
                  New requests
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPENING), setTraffic(TRAFFIC), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Requests and machines">
              <PlayerBar player={player} label="Send the requests">
                <b>{(clock ?? end).toFixed(1)} s</b> of {end} s · <b>{n((now ?? result).answered)}</b> {now ? "answered" : `of ${n(total)} answered`}, <b>{n((now ?? result).late)}</b> gave up, <b>{n((now ?? result).stale)}</b> saw old data,{" "}
                <b>{n((now ?? result).lost)}</b> lost
              </PlayerBar>
              <Diagram design={live} traffic={liveTraffic} result={result} now={now} clock={clock} />
              <WaitChart result={result} clock={clock} />
              <dl className="viz-stats">
                <div data-status={result.late ? "bad" : undefined}>
                  <dt>Answered in time</dt>
                  <dd>
                    {share(result.answered / total)}
                    <small>{result.late ? `${n(result.late)} of ${n(total)} gave up` : `all ${n(total)}`}</small>
                  </dd>
                </div>
                <div>
                  <dt>Typical wait</dt>
                  <dd>
                    {time(result.median)}
                    <small>slowest 1%: {time(result.p99)}{Number.isFinite(result.p99) ? " or more" : ""}</small>
                  </dd>
                </div>
                <div data-status={result.stale ? "bad" : undefined}>
                  <dt>Missed what they saved</dt>
                  <dd>
                    {n(result.stale)}
                    <small>of {n(result.ownReads)} who looked soon after</small>
                  </dd>
                </div>
                <div data-status={result.lost ? "bad" : undefined}>
                  <dt>Saved, then lost</dt>
                  <dd>
                    {n(result.lost)}
                    <small>of {n(result.saved)} saved</small>
                  </dd>
                </div>
              </dl>
              <MoveFigure />
            </section>

            {learning ? <Lesson label="Lesson: database scaling" steps={steps} onClose={() => go("database-scaling")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="db-goals">
              <h2 id="db-goals">
                Keep the shop running: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">
                Your design is always tested with {TRAFFIC.reads} reads and {TRAFFIC.writes} writes a second, a big customer and a leader that dies, whatever is playing above. Once it passes, try it with 6 machines.
              </p>
            </section>
            <section className="panel" aria-labelledby="db-paper">
              <h2 id="db-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>writes</dt>
                <dd>
                  {liveTraffic.writes} a second × {Math.round(writeTime * 1000)} ms ÷ {live.shards} {live.shards === 1 ? "shard" : "shards"} = <b>{pct(writing)}</b> of the time of every machine. Copies do not change this
                </dd>
                <dt>reads</dt>
                <dd>
                  {liveTraffic.reads} a second × {Math.round(readTime * 1000)} ms{asked > 1 ? ` × ${asked.toFixed(1)} shards asked` : ""} ÷ {machines(size)} = <b>{pct(reading)}</b>
                </dd>
                <dt>together</dt>
                <dd>
                  <b>{pct(writing + reading)}</b> busy{writing + reading > 1 ? ". Above 100% the line only grows" : writing + reading > 0.7 ? ". Above about 70%, small bursts already make long lines" : ", which leaves room for bursts"}
                </dd>
                <dt>for 70%</dt>
                <dd>{Number.isFinite(needed) ? <><b>{machines(needed)}</b> per shard would do, if all shards were equally busy</> : "No number of copies is enough: the writes alone are too much. Only more shards help"}</dd>
                <dt>one dies</dt>
                <dd>{live.copies === 1 ? `Its shard is gone for ${DB.restart} s, until the machine is back` : `The others in its shard take over its reads: ${pct(writing + (reading * live.copies) / (live.copies - 1))} busy`}</dd>
                <dt>assumed</dt>
                <dd>All times are round numbers, not measurements. A machine does one thing at a time, and load is even: no big customer, not all writes on one date.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The shop, and every machine with its line ───────────────────────── */

const H = 388;
const BOX = { w: 138, h: 60, x: 158, pitch: 155 };
const SQUARES = { columns: 11, rows: 2, pitch: 8 };
const SPOTS = [0, 1, 2, 3];
/** Seconds of the simulation that a request takes to cross the picture. */
const TRIP = 0.3;

function Diagram({ design, traffic, result, now, clock }: { design: DbDesign; traffic: DbTraffic; result: DbResult; now: DbSample | null; clock: number | null }) {
  const tip = useTooltip();
  // Design and result come from the same render, so their sizes always fit.
  const { shards, copies } = design;
  const row = H / SPOTS.length;
  const boxTop = (s: number) => row * s + (row - BOX.h) / 2;
  const left = (m: number) => BOX.x + (m % copies) * BOX.pitch;
  const shardOf = (m: number) => Math.floor(m / copies);
  const TRUNK = 134;
  const MID = H / 2;
  const laneIn = (s: number) => boxTop(s) - 9;
  const laneOut = (s: number) => boxTop(s) + BOX.h + 9;
  const last = result.samples.at(-1)!;
  // At rest, the picture shows each line at its longest.
  const peaks = React.useMemo(() => result.machines.map((_, m) => Math.max(...result.samples.map((s) => s.line[m]!))), [result]);
  const unit = pileUnit(Math.max(...peaks), SQUARES.columns * SQUARES.rows);
  const deadNow = (m: number) => (now ? now.line[m] === -1 : copies > 1 && result.crashed === m);
  const leaders = (now ?? last).leaders;

  const path = (move: DbMove): Point[] => {
    const s = shardOf(move.machine);
    const x = left(move.machine) + BOX.w / 2;
    if (move.kind === "change") return [[left(move.from) + BOX.w / 2, boxTop(s) + BOX.h], [left(move.from) + BOX.w / 2, laneOut(s)], [x, laneOut(s)], [x, boxTop(s) + BOX.h]];
    return [[106, MID], [TRUNK, MID], [TRUNK, laneIn(s)], [x, laneIn(s)], [x, boxTop(s)]];
  };
  const dots = clock === null ? [] : result.moves.flatMap((move, i) => {
    const f = (clock - move.at) / (move.kind === "change" ? DB.ship : TRIP);
    return f >= 0 && f <= 1 ? [{ i, kind: move.kind, at: along(path(move), f) }] : [];
  });
  const elapsed = Math.min(DB.duration, Math.max(DB.sample, clock ?? DB.duration));

  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {machines(shards * copies)} at work <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">reads</li>
        <li data-key="kv">writes</li>
        <li data-db="change">changes a copy repeats</li>
      </ul>
      <svg
        viewBox={`-2 -2 766 ${H + 4}`}
        role="img"
        aria-label={`${shards} shards with ${copies} machines each. ${n(result.answered)} answered, ${n(result.late)} gave up, ${n(result.stale)} saw old data, ${n(result.lost)} saved orders lost. ${result.machines.map((m, i) => `Machine ${i + 1}: busy ${pct((m.reading + m.writing + m.repeating) / DB.duration)}`).join(", ")}.`}
      >
        {SPOTS.flatMap((s) => SPOTS.map((k) => (s < shards && k < copies ? null : <rect key={`${s}-${k}`} className="db-spot" x={BOX.x + k * BOX.pitch} y={boxTop(s)} width={BOX.w} height={BOX.h} />)))}
        <path className="ah-wire" d={`M106 ${MID} H${TRUNK} M${TRUNK} ${Math.min(MID, laneIn(0))} V${Math.max(MID, laneIn(shards - 1))}`} />
        {Array.from({ length: shards }, (_, s) => (
          <path key={s} className="ah-wire" d={`M${TRUNK} ${laneIn(s)} H${left(copies - 1) + BOX.w / 2}`} />
        ))}
        {result.machines.map((_, m) => {
          const s = shardOf(m);
          const x = left(m) + BOX.w / 2;
          return <path key={m} className="ah-wire" data-off={deadNow(m) ? "" : undefined} d={`M${x} ${laneIn(s)} V${boxTop(s)}${copies > 1 ? ` M${x} ${boxTop(s) + BOX.h} V${laneOut(s)}` : ""}`} />;
        })}
        {copies > 1 ? Array.from({ length: shards }, (_, s) => <path key={s} className="ah-wire" d={`M${left(0) + BOX.w / 2} ${laneOut(s)} H${left(copies - 1) + BOX.w / 2}`} />) : null}
        {dots.map((d) => (
          <circle key={d.i} className="db-dot" data-kind={d.kind} cx={d.at[0]} cy={d.at[1]} r={3.2} />
        ))}

        <g className="ah-part">
          <rect x={0} y={MID - 48} width={106} height={96} />
          <text className="ah-name" x={12} y={MID - 24}>
            Shop
          </text>
          <text className="ah-value" x={12} y={MID + 1}>
            {traffic.reads} reads
          </text>
          <text className="ah-value" x={12} y={MID + 20}>
            {traffic.writes} writes
          </text>
          <text className="ah-note" x={12} y={MID + 38}>
            a second
          </text>
        </g>

        {result.machines.map((_, m) => {
          const s = shardOf(m);
          const [x, y] = [left(m), boxTop(s)];
          const dead = deadNow(m);
          const lead = leaders[s] === m;
          const line = now ? Math.max(0, now.line[m]!) : peaks[m]!;
          const work = (now ?? last).work[m]!;
          const busy = work.reduce((a, b) => a + b, 0) / elapsed;
          const squares = Math.min(SQUARES.columns * SQUARES.rows, Math.ceil(line / unit));
          const W = BOX.w - 20 - 32;
          let from = x + 10;
          const kinds = ["read", "write", "change"] as const;
          return (
            <g
              key={m}
              className={`ah-part${lead ? " db-lead" : ""}`}
              data-bad={dead ? "" : undefined}
              onPointerMove={tip.show(`Shard ${s + 1}, ${dead ? "dead" : lead ? "leader" : "copy"}. ${now ? "In line now" : "Longest line"}: ${n(line)}. Time spent${now ? " so far" : ""}: ${pct(work[0] / elapsed)} reads, ${pct(work[1] / elapsed)} writes, ${pct(work[2] / elapsed)} repeating writes`)}
              onPointerLeave={tip.hide}
            >
              <rect x={x} y={y} width={BOX.w} height={BOX.h} />
              <text className="ah-name" x={x + 10} y={y + 15}>
                {dead ? "dead" : lead ? (shards > 1 ? `leader ${s + 1}` : "leader") : "copy"}
              </text>
              <text className="db-pct" x={x + BOX.w - 10} y={y + 33} textAnchor="end">
                {dead && now ? "" : n(line)}
              </text>
              <g>
                {Array.from({ length: squares }, (_, k) => (
                  <rect key={k} className="db-line" x={x + 10 + (k % SQUARES.columns) * SQUARES.pitch} y={y + 22 + Math.floor(k / SQUARES.columns) * SQUARES.pitch} width={SQUARES.pitch - 2} height={SQUARES.pitch - 2} />
                ))}
                <rect className="db-track" x={x + 10} y={y + 43} width={W} height={9} />
                {work.map((seconds, k) => {
                  const w = Math.min(W - (from - x - 10), (seconds / elapsed) * W);
                  const bar = <rect key={kinds[k]} className="db-work" data-kind={kinds[k]} x={from} y={y + 43} width={Math.max(0, w)} height={9} />;
                  from += w;
                  return bar;
                })}
              </g>
              <text className="db-pct" x={x + BOX.w - 10} y={y + 51} textAnchor="end">
                {pct(Math.min(1, busy))}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {now ? "Squares and number: requests and changes in line now" : "Squares and number: each line at its longest"}
        {unit > 1 ? `, ${unit} to a square` : ""}. Bar: share of time the machine was busy{now ? " so far" : ""}. Dashed: room for more machines.
        {shards > 1 ? ` The busiest shard gets ${pct(result.topShard)} of the writes.` : ""}
      </p>
      {tip.node}
    </div>
  );
}

/* ── How long people wait ────────────────────────────────────────────── */

const BUCKET = 0.25;

function WaitChart({ result, clock }: { result: DbResult; clock: number | null }) {
  const tip = useTooltip();
  const W = 760;
  const Hc = 172;
  const M = { left: 46, right: 20, top: 22, bottom: 30 };
  const rows = React.useMemo(() => {
    const waits: number[][] = Array.from({ length: DB.duration / BUCKET }, () => []);
    for (const r of result.requests) waits[Math.min(waits.length - 1, Math.floor(r.sent / BUCKET))]!.push(r.fate === "ok" ? r.end! - r.sent : DB.timeout);
    return waits.map((w) => {
      w.sort((a, b) => a - b);
      const at = (q: number) => w[Math.max(0, Math.ceil(w.length * q) - 1)] ?? 0;
      return { half: at(0.5), slow: at(0.95), late: w.filter((v) => v >= DB.timeout).length, count: w.length };
    });
  }, [result]);
  const x = (t: number) => M.left + (t / DB.duration) * (W - M.left - M.right);
  const y = (v: number) => Hc - M.bottom - (v / DB.timeout) * (Hc - M.top - M.bottom);
  const line = (key: "half" | "slow") => rows.map((r, i) => `${i ? "L" : "M"}${x((i + 0.5) * BUCKET).toFixed(1)} ${y(r[key]).toFixed(1)}`).join(" ");
  const shown = clock === null ? W : x(Math.min(DB.duration, clock));
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">How long people wait, by when they asked</h2>
      <ul className="viz-legend">
        <li data-key="weights">half wait longer than this</li>
        <li data-key="kv">one in twenty waits longer than this</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${Hc}`} role="img" aria-label={`Waiting time over ${DB.duration} seconds. Half of all people wait ${time(result.median)} or more. ${n(result.late)} give up after ${DB.timeout} seconds.`}>
        {[0, 0.5, 1, 1.5, 2].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">
              {v} s
            </text>
          </g>
        ))}
        <text className="chart-ref-text" x={W - M.right} y={y(DB.timeout) - 7} textAnchor="end">
          people give up
        </text>
        {result.crashed === null ? null : (
          <g>
            <path className="chart-ref" d={`M${x(DB.crash)} ${M.top} V${Hc - M.bottom}`} />
            <text className="chart-ref-text" x={x(DB.crash)} y={M.top - 7} textAnchor="middle">
              a leader dies
            </text>
          </g>
        )}
        {Array.from({ length: DB.duration / 2 + 1 }, (_, i) => i * 2).map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={Hc - M.bottom + 17} textAnchor="middle">
            {t} s
          </text>
        ))}
        <clipPath id="db-past">
          <rect x={0} y={0} width={shown} height={Hc} />
        </clipPath>
        <g clipPath="url(#db-past)">
          <path className="chart-line" d={line("slow")} />
          <path className="chart-line" data-series="1" d={line("half")} />
        </g>
        {clock === null ? null : <path className="playhead" d={`M${shown} ${M.top} V${Hc - M.bottom}`} />}
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={Hc - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const i = Math.min(rows.length - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * rows.length)));
            const r = rows[i]!;
            tip.show(`Asked at ${(i * BUCKET).toFixed(2)} s: half wait ${r.half >= DB.timeout ? "until they give up" : `${time(r.half)} or more`}; ${n(r.late)} of ${n(r.count)} give up`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      {tip.node}
    </div>
  );
}

/* ── Who moves when a shard is added ─────────────────────────────────── */

const PEOPLE = Array.from({ length: DB.customers }, (_, i) => `customer-${i}`);
const FROM = 4;
const CELLS = { columns: 13, pitch: 10, rows: 12 };

/** Where every customer sits before and after. Those who stay keep their place; newcomers fill the gaps. */
function seats(ring: boolean) {
  const [before, after] = ring ? [dbRing(FROM), dbRing(FROM + 1)] : [(k: string) => dbModuloShard(k, FROM), (k: string) => dbModuloShard(k, FROM + 1)];
  const taken: boolean[][] = Array.from({ length: FROM + 1 }, () => []);
  const people = PEOPLE.map((k) => {
    const [a, b] = [before(k), after(k)];
    const seat = taken[a]!.push(true) - 1;
    return { a, b, seat, next: seat };
  });
  for (const p of people) if (p.a !== p.b) taken[p.a]![p.seat] = false;
  for (const p of people) {
    if (p.a === p.b) continue;
    const free = taken[p.b]!.indexOf(false);
    p.next = free >= 0 ? free : taken[p.b]!.length;
    taken[p.b]![p.next] = true;
  }
  const count = (key: "a" | "b") => Array.from({ length: FROM + 1 }, (_, s) => people.filter((p) => p[key] === s).length);
  return { people, before: count("a"), after: count("b"), moved: people.filter((p) => p.a !== p.b).length };
}

function MoveFigure() {
  const [ring, setRing] = React.useState(false);
  const [added, setAdded] = React.useState(false);
  const plan = React.useMemo(() => seats(ring), [ring]);
  const f = useEased([added ? 1 : 0])[0]!;
  const W = 760;
  const COLUMN = W / (FROM + 1);
  const TOP = 24;
  const place = (shard: number, seat: number): Point => [shard * COLUMN + 6 + (seat % CELLS.columns) * CELLS.pitch, TOP + 8 + Math.floor(seat / CELLS.columns) * CELLS.pitch];
  const sizes = added ? plan.after : plan.before;
  const height = CELLS.rows * CELLS.pitch + 14;
  return (
    <div className="viz-figure">
      <div className="wire-nav db-nav">
        <h2 className="viz-figure-title">Add a shard</h2>
        <button type="button" className="try" aria-pressed={!ring} onClick={() => setRing(false)}>
          Remainder
        </button>
        <button type="button" className="try" aria-pressed={ring} onClick={() => setRing(true)}>
          Ring
        </button>
        <button type="button" className="try" onClick={() => setAdded(!added)}>
          {added ? "Take it away" : "Add shard 5"}
        </button>
      </div>
      <ul className="viz-legend">
        <li data-key="weights">a customer who stays</li>
        <li data-key="kv">a customer who has to move</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${TOP + height + 2}`} role="img" aria-label={`${ring ? "Ring" : "Remainder"}: ${added ? "after" : "before"} adding shard 5 the shards hold ${sizes.join(", ")} customers. ${plan.moved} of ${DB.customers} move.`}>
        {sizes.map((size, s) => (
          <g key={s} className="ah-part" data-off={s === FROM && !added ? "" : undefined}>
            <rect x={s * COLUMN + 1} y={TOP} width={COLUMN - 10} height={height} />
            <text className="ah-name" x={s * COLUMN + 2} y={14}>
              shard {s + 1}
            </text>
            <text className="db-pct" x={(s + 1) * COLUMN - 10} y={14} textAnchor="end">
              {s === FROM && !added ? "" : size}
            </text>
          </g>
        ))}
        {[false, true].map((moving) =>
          plan.people.map((p, i) => {
            if ((p.a !== p.b) !== moving) return null;
            const [x1, y1] = place(p.a, p.seat);
            const [x2, y2] = place(p.b, p.next);
            return <rect key={i} className="db-key" data-moved={moving && (added || f > 0) ? "" : undefined} x={x1 + (x2 - x1) * f} y={y1 + (y2 - y1) * f} width={7.5} height={7.5} />;
          }),
        )}
      </svg>
      <p className="viz-axis-text" data-steady="">
        {ring
          ? `Every shard sits at 100 places on a circle, and a customer belongs to the next place. Shard 5 takes a piece from each: ${plan.moved} of ${DB.customers} customers move, all of them to the new shard.`
          : `The shard is the remainder of the customer's hash, divided by the number of shards. With 5 instead of 4 nearly every remainder changes: ${plan.moved} of ${DB.customers} customers move, most of them between old shards.`}
      </p>
    </div>
  );
}
