import * as React from "react";
import { STEP_COST, serveWorkload, simulateBatching, summarizeBatching, type BatchPolicy, type BatchRun, type LengthMix, type ServeRequest } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { BATCHING_STAGE } from "../study/serving";
import { go } from "../study/route";
import "./viz.css";

const COUNT = 16;
const POLICIES: readonly { id: BatchPolicy; name: string; note: string }[] = [
  { id: "static", name: "Static batching", note: "load a batch, run it until the last one is done" },
  { id: "continuous", name: "Continuous batching", note: "refill a slot as soon as it is free" },
];
const MIX_LABEL: Record<LengthMix, string> = { same: "Same", mixed: "Mixed", "long-prompt": "One huge prompt" };
const n = (x: number) => x.toLocaleString("en-US");
const time = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(0)} ms`);

interface State {
  slots: number;
  rate: number;
  mix: LengthMix;
  /** Most prompt tokens read per step; 0 for no limit. */
  chunk: number;
  seed: number;
}

export function BatchingPage({ tab }: { tab: string | null }) {
  const [s, setS] = React.useState<State>({ slots: 4, rate: 8, mix: "mixed", chunk: 0, seed: 1 });
  const [picked, setPicked] = React.useState<number | null>(null);
  const player = usePlayer(12);
  // A slider shows its finished result at once; an example is played.
  const set = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.finish();
  };
  const watch = (patch: Partial<State>) => {
    setS((prev) => ({ ...prev, ...patch }));
    player.show(0, 1);
  };
  const base = { slots: 4, rate: 8, mix: "mixed", chunk: 0, seed: 1 } as const;
  const is = (patch: Partial<State>) => Object.entries({ ...base, ...patch }).every(([k, v]) => s[k as keyof State] === v);
  const preset = (patch: Partial<State>, label: string) => ({ label, run: () => watch({ ...base, ...patch }), on: is(patch) });

  const requests = React.useMemo(() => serveWorkload(COUNT, s.rate, s.mix, s.seed), [s.rate, s.mix, s.seed]);
  const runs = React.useMemo(
    () => POLICIES.map((p) => {
      const run = simulateBatching(requests, s.slots, p.id, s.chunk || null);
      return { ...p, run, sum: summarizeBatching(requests, run, s.slots) };
    }),
    [requests, s.slots, s.chunk],
  );
  const [fixed, live] = [runs[0]!.sum, runs[1]!.sum];
  const span = Math.max(...runs.map((r) => r.run.end));

  const now = player.t * span;

  const steps: LessonStep[] = [
    {
      title: "Many requests, one step",
      body: (
        <>
          <p>
            To write one token, the GPU must read all of the model's weights. Reading them for one request or for eight takes almost the same time. So serving several requests <b>in one batch</b> is nearly
            free.
          </p>
          <p>Each row below is a <b>slot</b>: a place in the batch. Blue is reading a prompt, orange is writing the answer.</p>
        </>
      ),
      tries: [preset({ slots: 1 }, "1 slot"), preset({}, "4 slots"), preset({ slots: 8 }, "8 slots")],
      watch: "Tokens per second for continuous batching. More slots, more tokens, on the same GPU.",
    },
    {
      title: "Static batching waits for the slowest",
      body: (
        <>
          <p>
            The simple way is to load a batch and run it to the end. But answers have different lengths. A request that finishes early leaves its slot idle, drawn with stripes, until the longest one is
            done.
          </p>
          <p>
            <b>Continuous batching</b> checks after every step. A finished request leaves and the next in line takes its place.
          </p>
        </>
      ),
      tries: [preset({}, "Mixed lengths"), preset({ mix: "same" }, "Same length")],
      watch: "The stripes. With equal lengths there is far less to waste, so the two are much closer.",
    },
    {
      title: "Most of the wait is in the queue",
      body: (
        <>
          <p>Users feel the time until the first word appears. Under each chart is the queue: how many requests have arrived but have no slot yet.</p>
          <p>If requests keep arriving faster than they can be served, the queue keeps growing. Better scheduling moves that point, but does not remove it.</p>
        </>
      ),
      tries: [preset({ rate: 2 }, "2 per second"), preset({ rate: 8 }, "8 per second"), preset({ rate: 20 }, "20 per second")],
      watch: "First token, on average. At 2 per second continuous batching has almost no queue. At 20, even it falls behind.",
    },
    {
      title: "A huge prompt freezes everyone",
      body: (
        <>
          <p>
            One request here brings a 6,000-token prompt. Read in one go, it makes a single very long step, and every other answer in the batch stops until it is done. A user sees the text freeze.
          </p>
          <p>
            <b>Chunked prefill</b> reads the prompt a piece at a time, so the others keep writing in between.
          </p>
        </>
      ),
      tries: [preset({ mix: "long-prompt" }, "Read it whole"), preset({ mix: "long-prompt", chunk: 256 }, "256 tokens at a time")],
      watch: "The longest pause drops from over 600 ms to under 50. The price: the huge request waits a little longer for its own first token.",
    },
  ];

  return (
    <VisualizerPage
      route="continuous-batching"
      tab={tab}
      name="Continuous batching"
      title="Never let a slot wait for the slowest request."
      lede="The same 16 requests are served twice, on the same clock: once in fixed batches, once with slots that refill at every step. Change the traffic and see where the time goes."
      code={{
        title: "A batch scheduler in plain Python",
        body: (
          <>
            <code>admit</code> decides who gets a slot and holds the whole difference between the two methods. <code>share_reading</code> splits long prompts. This is the reference answer to the exercise in
            the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.continuousBatching}
      questions={BATCHING_STAGE.questions}
      compute={BATCHING_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="Serving settings">
              <Slider label="Slots in the batch" value={s.slots} min={1} max={8} onChange={(slots) => set({ slots })} />
              <Slider label="Requests per second" value={s.rate} min={1} max={20} onChange={(rate) => set({ rate })} />
              <Segmented label="Prompts and answers" value={s.mix} options={(["same", "mixed", "long-prompt"] as const).map((m) => ({ value: m, label: m === "long-prompt" ? "One huge" : MIX_LABEL[m], title: MIX_LABEL[m] }))} onChange={(mix) => set({ mix })} />
              <Segmented label="Prompt tokens per step" value={s.chunk} options={[{ value: 0, label: "No limit" }, { value: 512, label: "512" }, { value: 256, label: "256" }]} onChange={(chunk) => set({ chunk })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => watch({ seed: s.seed + 1 })}>
                  New traffic
                </button>
                <button type="button" className="try" disabled={picked === null} onClick={() => setPicked(null)}>
                  Clear selection
                </button>
              </div>
              <p className="ctl-hint">Step times are simple assumed numbers, not a measurement of any GPU. Click a request to follow it in both charts.</p>
            </aside>

            <section className="viz-main" aria-label="Two schedules for the same requests">
              <PlayerBar player={player} label="Serve the requests">
                <b>{(now / 1000).toFixed(1)} s</b> of {(span / 1000).toFixed(1)} s · the same clock for both
              </PlayerBar>
              {runs.map((r) => (
                <Schedule key={r.id} name={r.name} note={r.note} id={r.id} run={r.run} requests={requests} slots={s.slots} span={span} now={player.t < 1 ? now : null} picked={picked} onPick={(i) => setPicked((p) => (p === i ? null : i))} />
              ))}
              <dl className="viz-stats">
                <Compare label="Tokens per second" now={live.tokensPerSecond.toFixed(0)} was={fixed.tokensPerSecond.toFixed(0)} />
                <Compare label="First token, average" now={time(live.meanFirstToken)} was={time(fixed.meanFirstToken)} />
                <Compare label="Longest pause" now={time(live.longestPause)} was={time(fixed.longestPause)} />
                <Compare label="Slot time put to use" now={`${(live.slotUse * 100).toFixed(0)}%`} was={`${(fixed.slotUse * 100).toFixed(0)}%`} />
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: continuous batching" steps={steps} onClose={() => go("continuous-batching")} /> : null}
          </div>
          <div className="below">
            {picked === null ? (
              <section className="panel" aria-labelledby="cb-step">
                <h2 id="cb-step">What one step costs here</h2>
                <dl className="viz-facts">
                  <dt>every step</dt>
                  <dd>{STEP_COST.step} ms, whatever the batch size: reading the weights</dd>
                  <dt>reading</dt>
                  <dd>+ {STEP_COST.read} ms for each prompt token</dd>
                  <dt>writing</dt>
                  <dd>+ {STEP_COST.write} ms for each request writing a token</dd>
                  <dt>so</dt>
                  <dd>
                    1 request writes at {(1000 / (STEP_COST.step + STEP_COST.write)).toFixed(0)} tokens per second; a full batch of {s.slots} at {((1000 * s.slots) / (STEP_COST.step + STEP_COST.write * s.slots)).toFixed(0)}
                  </dd>
                </dl>
              </section>
            ) : (
              <section className="panel" aria-labelledby="cb-req">
                <h2 id="cb-req">Request {picked + 1}</h2>
                <dl className="viz-facts">
                  <dt>size</dt>
                  <dd>
                    reads {n(requests[picked]!.prompt)} tokens, writes {n(requests[picked]!.output)}
                  </dd>
                  <dt>arrives</dt>
                  <dd>at {time(requests[picked]!.arrival)}</dd>
                  {runs.map((r) => (
                    <React.Fragment key={r.id}>
                      <dt>{r.id}</dt>
                      <dd>
                        queues for <b>{time(r.run.admitted[picked]! - requests[picked]!.arrival)}</b>, first token after <b>{time(r.run.tokenTimes[picked]![0]! - requests[picked]!.arrival)}</b>, done after{" "}
                        <b>{time(r.run.tokenTimes[picked]!.at(-1)! - requests[picked]!.arrival)}</b>
                      </dd>
                    </React.Fragment>
                  ))}
                </dl>
              </section>
            )}
            <section className="panel" aria-labelledby="cb-real">
              <h2 id="cb-real">How this differs from a real engine</h2>
              <dl className="viz-facts">
                <dt>memory</dt>
                <dd>Slots are a fixed number here. Real engines admit requests while there is room for their KV caches.</dd>
                <dt>eviction</dt>
                <dd>When memory runs out, a real engine pauses a request and restarts it later. That never happens here.</dd>
                <dt>order</dt>
                <dd>First come, first served, which is also the usual default.</dd>
                <dt>static</dt>
                <dd>A batch starts with whoever is waiting. Some systems wait for a full batch, which is slower still at low traffic.</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

function Compare({ label, now, was }: { label: string; now: string; was: string }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>
        {now}
        <small>static: {was}</small>
      </dd>
    </div>
  );
}

/* ── Slots over time, with the queue underneath ──────────────────────── */

const NICE = [100, 200, 500, 1000, 2000, 5000, 10_000];

function Schedule({ name, note, id, run, requests, slots, span, now, picked, onPick }: { name: string; note: string; id: BatchPolicy; run: BatchRun; requests: readonly ServeRequest[]; slots: number; span: number; now: number | null; picked: number | null; onPick: (request: number) => void }) {
  const tip = useTooltip();
  const W = 820;
  const M = { left: 52, right: 12 };
  const LANE = slots > 5 ? 19 : 24;
  const QUEUE = 34;
  const lanesH = slots * LANE;
  const queueTop = lanesH + 14;
  const H = queueTop + QUEUE + 22;
  const x = (t: number) => M.left + (t / span) * (W - M.left - M.right);
  const tick = NICE.find((v) => span / v <= 9) ?? 20_000;
  const events = requests.flatMap((r, i) => [{ t: r.arrival, d: 1 }, { t: run.admitted[i]!, d: -1 }]).sort((a, b) => a.t - b.t || b.d - a.d);
  let waiting = 0;
  // The height is always out of all requests, so the two charts can be compared directly.
  const qy = (count: number) => queueTop + QUEUE - (count / COUNT) * QUEUE;
  let area = `M${M.left} ${qy(0)}`;
  for (const e of events) {
    area += ` H${x(e.t).toFixed(1)}`;
    waiting += e.d;
    area += ` V${qy(waiting).toFixed(1)}`;
  }
  // Counted at each arrival, leaving out requests that get a slot the moment they arrive.
  const realPeak = Math.max(0, ...requests.map((r) => requests.filter((q, j) => q.arrival <= r.arrival && run.admitted[j]! > r.arrival).length));
  const until = now ?? span;
  const total = run.tokenTimes.reduce((sum, times) => sum + times.length, 0);
  const written = now === null ? total : run.tokenTimes.reduce((sum, times) => sum + times.filter((t) => t <= now).length, 0);
  const inQueue = now === null ? [] : requests.flatMap((r, i) => (r.arrival <= now && run.admitted[i]! > now ? [i] : []));
  const edge = x(until);
  const chipsW = inQueue.length * 19;
  const chipsX = edge + 8 + chipsW > W - M.right ? edge - 8 - chipsW : edge + 8;
  const label = { read: "reading its prompt", write: "writing", held: "finished, slot still held" } as const;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        {name} <span className="tag">simulated</span>
        <span className="slot-score">
          <b>{n(written)}</b> of {n(total)} tokens written{now !== null && now >= run.end ? " · done" : ""}
        </span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">reading a prompt</li>
        <li data-key="kv">writing</li>
        {id === "static" ? <li data-key="reserve">finished, still holding its slot</li> : null}
        <li data-key="plain">{note}</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label={`${name}: ${COUNT} requests on ${slots} slots, done at ${time(run.end)}. Up to ${realPeak} waiting.`}>
        <defs>
          <clipPath id={`cb-past-${id}`}>
            <rect x={0} y={0} width={edge} height={H} />
          </clipPath>
          <pattern id={`cb-hatch-${id}`} width={5} height={5} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <path className="viz-hatch" data-strong="" d="M0 0 V5" />
          </pattern>
        </defs>
        {Array.from({ length: slots }, (_, i) => (
          <g key={i}>
            <rect className="slot-lane" x={M.left} y={i * LANE + 1} width={W - M.left - M.right} height={LANE - 3} />
            <text className="chart-tick" x={M.left - 8} y={i * LANE + LANE / 2 + 3} textAnchor="end">
              slot {i + 1}
            </text>
          </g>
        ))}
        <g clipPath={`url(#cb-past-${id})`}>
        {run.segments.map((seg, i) => {
          const width = x(seg.end) - x(seg.start);
          const dim = picked !== null && picked !== seg.request;
          return (
            <g
              key={i}
              className="slot-seg"
              data-dim={dim ? "" : undefined}
              onClick={() => onPick(seg.request)}
              onPointerMove={tip.show(`Request ${seg.request + 1}: ${label[seg.state]}, ${time(seg.start)} to ${time(seg.end)}`)}
              onPointerLeave={tip.hide}
            >
              <rect
                className={seg.state === "read" ? "mem-weights" : seg.state === "write" ? "mem-kv" : undefined}
                style={seg.state === "held" ? { fill: `url(#cb-hatch-${id})` } : undefined}
                x={x(seg.start)}
                y={seg.slot * LANE + 1}
                width={Math.max(1, width - (seg.state === "read" ? 0 : 1.5))}
                height={LANE - 3}
              />
              {seg.state === "write" && width > 20 ? (
                <text className="slot-number" x={x(seg.start) + 5} y={seg.slot * LANE + LANE / 2 + 3.5}>
                  {seg.request + 1}
                </text>
              ) : null}
            </g>
          );
        })}
        <path className="queue-area" d={`${area} H${W - M.right} V${qy(0)} Z`} />
        </g>
        <text className="chart-tick" x={M.left - 8} y={queueTop + QUEUE - 12} textAnchor="end">
          queue
        </text>
        <path className="chart-grid" d={`M${M.left} ${qy(0)} H${W - M.right}`} />
        {now === null ? (
          <text className="slot-queue-text" x={W - M.right} y={queueTop + 10} textAnchor="end">
            {realPeak === 0 ? "nobody waits" : `up to ${realPeak} waiting`}
          </text>
        ) : (
          <g className="slot-now">
            <path d={`M${edge} 0 V${qy(0)}`} />
            {inQueue.map((request, i) => (
              <g key={request} transform={`translate(${chipsX + i * 19} ${queueTop + 9})`}>
                <rect width={17} height={16} rx={2} />
                <text x={8.5} y={11.5} textAnchor="middle">
                  {request + 1}
                </text>
              </g>
            ))}
          </g>
        )}
        {Array.from({ length: Math.floor(span / tick) + 1 }, (_, i) => i * tick).map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={H - 6} textAnchor={t === 0 ? "start" : "middle"}>
            {t / 1000} s
          </text>
        ))}
      </svg>
      {tip.node}
    </div>
  );
}
