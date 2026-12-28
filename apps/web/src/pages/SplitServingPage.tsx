import * as React from "react";
import { judgeSplit, LIMITS, inTime, makeTraffic, moveSeconds, SECONDS, scoreSplit, SERVER, serveSplit, SPLIT_GOALS, stepSeconds, type Served, type SplitDesign, type SplitLoad, type SplitRun, type Traffic } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { go } from "../study/route";
import { SPLIT_SERVING_STAGE } from "../study/split-serving";
import "./viz.css";
import "./split-serving.css";

const OPEN: SplitDesign = { split: false, gpus: 8, readers: 2, chunk: 0, link: 100 };
const LOAD: SplitLoad = { traffic: "mixed", rate: 20 };
const SEED = 1;
const TRAFFIC: Readonly<Record<Traffic, readonly [string, string]>> = {
  chats: ["Chats", "Prompts of about 500 tokens, answers of about 400"],
  mixed: ["Mixed", "3 in 10 bring a document"],
  documents: ["Documents", "Prompts of about 8,000 tokens, answers of about 150"],
};
const percent = (v: number) => `${Math.round(v * 100)}%`;
const exact = (v: number) => `${(v * 100).toFixed(1)}%`;
const time = (s: number) => (s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(1)} s`);
const whole = (v: number) => Math.round(v).toLocaleString("en-US");
const same = (a: object, b: object) => JSON.stringify(a) === JSON.stringify(b);
const isLong = (r: { readonly prompt: number }) => r.prompt > SERVER.together;

/** Seconds of the traffic that the figures show, and how long before the followed request they begin. */
const VIEW = 1.6;
const BEFORE = 0.15;

export function SplitServingPage({ tab }: { tab: string | null }) {
  const player = usePlayer(14);
  const [design, setDesign] = React.useState<SplitDesign>(OPEN);
  const [load, setLoad] = React.useState<SplitLoad>(LOAD);
  const [seed, setSeed] = React.useState(SEED);
  const change = (patch: Partial<SplitDesign>) =>
    (player.finish(),
    setDesign((d) => {
      const next = { ...d, ...patch };
      if (next.gpus < 2) next.split = false;
      return { ...next, readers: Math.max(1, Math.min(next.readers, next.gpus - 1)) };
    }));
  const pick = React.useRef((readers: number) => change(readers ? { split: true, readers } : { split: false })).current;
  const vary = (patch: Partial<SplitLoad>) => (player.finish(), setLoad((l) => ({ ...l, ...patch })));

  const settings = React.useDeferredValue(React.useMemo(() => ({ design, load, seed }), [design, load, seed]));
  const { run, score, traffic } = React.useMemo(() => {
    const traffic = makeTraffic(settings.load, SECONDS, settings.seed);
    const run = serveSplit(settings.design, traffic);
    return { run, traffic, score: scoreSplit(run, settings.design.gpus) };
  }, [settings]);
  const judged = React.useMemo(() => judgeSplit(settings.design), [settings.design]);
  const followed = React.useMemo(() => {
    const later = run.requests.filter((r) => r.arrive > 5);
    return later.find(isLong) ?? later[0] ?? run.requests[0]!;
  }, [run]);
  const from = followed.arrive - BEFORE;
  const now = from + player.t * VIEW;
  const split = settings.design.split;

  const preset = (label: string, d: Partial<SplitDesign>, l: SplitLoad = LOAD) => {
    const full = { ...OPEN, ...d };
    return { label, run: () => (setDesign(full), setLoad(l), setSeed(SEED), player.show(0, 1)), on: same(design, full) && same(load, l) && seed === SEED };
  };

  const goals = [
    { text: `${percent(SPLIT_GOALS.good)} of all requests in time`, now: exact(judged.good) },
    { text: `95 of 100 never pause longer than ${SPLIT_GOALS.pause * 1000} ms`, now: `${(judged.pause * 1000).toFixed(0)} ms` },
    { text: `at most ${SPLIT_GOALS.gpus} GPUs`, now: String(settings.design.gpus) },
    { text: `links of at most ${SPLIT_GOALS.link} Gbit/s`, now: split ? `${settings.design.link} Gbit/s` : "not needed" },
  ];

  const steps: LessonStep[] = [
    {
      title: "Everybody waits for a long prompt",
      body: (
        <>
          <p>
            Reading a prompt (<b>prefill</b>) is one big calculation. Writing (<b>decode</b>) is many tiny steps, one token each. Here, every GPU does both.
          </p>
          <p>When a long document arrives, the GPU reads it in one go. All answers it was writing stand still until that is done.</p>
        </>
      ),
      tries: [preset("Only chats", {}, { traffic: "chats", rate: 20 }), preset("With documents", {})],
      watch: "With only chats, the longest pause is 63 ms for 95 of 100 people. With documents it is 824 ms, most of a second in the middle of a sentence. The red bars show it.",
    },
    {
      title: "Read in small bites",
      body: (
        <>
          <p>
            A simple cure: read only a few tokens of the prompt in each step, and write a token for everybody else in between. This is <b>chunked prefill</b>.
          </p>
          <p>The smaller the bite, the shorter the pause. But the document needs more steps, so its own first token comes later.</p>
        </>
      ),
      tries: [preset("1,024 a step", { chunk: 1024 }), preset("256 a step", { chunk: 256 }), preset("128 a step", { chunk: 128 })],
      watch: "With 1,024 tokens a step the pause is 53 ms, and with 256 it is 22 ms, so 96% are in time. With 128 it is 17 ms, but the first token takes up to 1.5 s instead of 0.9, and only 85% are in time.",
    },
    {
      title: "One reads, another writes",
      body: (
        <>
          <p>Or give each job its own GPUs. Some only read, and send the finished KV cache on. The others only write, and nothing ever gets in their way.</p>
          <p>Now you must choose how many do what, and that depends on the traffic. Documents need readers, chats need writers.</p>
        </>
      ),
      tries: [
        preset("Chats, 2 read", { split: true, readers: 2 }, { traffic: "chats", rate: 60 }),
        preset("Chats, 6 read", { split: true, readers: 6 }, { traffic: "chats", rate: 60 }),
        preset("Documents, 2 read", { split: true, readers: 2 }, { traffic: "documents", rate: 8 }),
        preset("Documents, 6 read", { split: true, readers: 6 }, { traffic: "documents", rate: 8 }),
      ],
      watch: "With 2 readers, 100% of the chats are in time, but only 9% of the documents. With 6 readers it is 11% and 91%. Look at the bars at the bottom right: the peak moves.",
    },
    {
      title: "The cache has to travel",
      body: (
        <>
          <p>
            The cache of 8,000 tokens is about <b>1 GB</b>. The writing GPU cannot start before it has arrived.
          </p>
          <p>On a slow link this takes longer than reading did. Then caches queue up behind each other, and every one waits for all those before it.</p>
        </>
      ),
      tries: [10, 25, 400].map((link) => preset(`${link} Gbit/s`, { split: true, readers: 6, link }, { traffic: "documents", rate: 8 })),
      watch: "At 10 Gbit/s, the first token takes up to 27 s, and 2% are in time. At 25 it is 1.8 s and 39%, at 400 about 1 s and 93%. The readers do the same work each time.",
    },
    {
      title: "Small services should share",
      body: (
        <>
          <p>Splitting needs at least two GPUs, even if both are bored most of the time. For a little traffic, one GPU that reads in small bites does the same.</p>
          <p>So split when there is enough work to keep both groups busy, and when long prompts and tight limits come together.</p>
        </>
      ),
      tries: [preset("1 shared GPU", { gpus: 1, readers: 1, chunk: 256 }, { traffic: "chats", rate: 5 }), preset("2 GPUs, split", { gpus: 2, readers: 1, split: true }, { traffic: "chats", rate: 5 })],
      watch: "Both serve 100% in time. The first token comes after 102 ms at most, or 62 ms if split. But that takes twice the GPUs, and they do nothing 44% of the time.",
    },
  ];

  return (
    <VisualizerPage
      route="split-serving"
      tab={tab}
      name="Splitting prefill and decode"
      title="Readers here, writers there."
      lede="Reading a prompt and writing an answer need different things from a GPU. Let them share, or give each its own GPUs, and see who has to wait."
      code={{
        title: "Shared and split serving, in Python",
        body: (
          <>
            <code>plan_step</code> decides what a shared GPU reads next, <code>serve_shared</code> and <code>serve_split</code> run the same requests both ways, and <code>gpus_needed</code> finds the ratio on paper. This is the reference answer to
            the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.splitServing}
      questions={SPLIT_SERVING_STAGE.questions}
      compute={SPLIT_SERVING_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The cluster and its traffic">
              <Segmented
                label="Every GPU"
                value={design.split ? "split" : "shared"}
                options={[
                  { value: "shared", label: "Does both" },
                  { value: "split", label: "Has one job", disabled: design.gpus < 2 },
                ]}
                onChange={(v) => change({ split: v === "split" })}
              />
              <Slider label="GPUs" value={design.gpus} min={1} max={8} onChange={(gpus) => change({ gpus })} />
              <Segmented label="GPUs that read" value={design.split ? design.readers : 0} options={Array.from({ length: 7 }, (_, i) => ({ value: i + 1, label: String(i + 1), disabled: !design.split || i + 1 >= design.gpus }))} onChange={(readers) => change({ readers })} />
              <Segmented
                label="Link of a GPU, Gbit/s"
                value={design.link}
                options={[10, 25, 100, 400].map((value) => ({ value, label: String(value), disabled: !design.split }))}
                onChange={(link) => change({ link })}
              />
              <Segmented
                label="Prompt tokens per step"
                value={design.chunk}
                options={[0, 1024, 512, 256, 128].map((value) => ({ value, label: value ? String(value) : "All", disabled: design.split, title: value ? "Chunked prefill" : "Whole prompts" }))}
                onChange={(chunk) => change({ chunk })}
              />
              <Segmented label="Traffic" value={load.traffic} options={(Object.keys(TRAFFIC) as Traffic[]).map((value) => ({ value, label: TRAFFIC[value][0], title: TRAFFIC[value][1] }))} onChange={(traffic) => vary({ traffic })} />
              <Slider label="Requests a second" value={load.rate} min={1} max={60} onChange={(rate) => vary({ rate })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New traffic
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setLoad(LOAD), setSeed(SEED), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The cluster at work">
              <PlayerBar player={player} label="traffic">
                <b>{whole((now - from) * 1000)} ms</b> of {VIEW * 1000} · {status(followed, now)}
              </PlayerBar>
              <GpuFigure run={run} design={settings.design} followed={followed} from={from} now={now} />
              <ScreenFigure run={run} followed={followed} from={from} now={now} />
              <dl className="viz-stats">
                <div data-status={score.good < 0.9 ? "bad" : undefined}>
                  <dt>In time</dt>
                  <dd>
                    {percent(score.good)}
                    <small>of {whole(traffic.length)} requests in 20 s</small>
                  </dd>
                </div>
                <div data-status={score.first > LIMITS.first ? "bad" : undefined}>
                  <dt>First token</dt>
                  <dd>
                    {time(score.first)}
                    <small>or less for 95 of 100</small>
                  </dd>
                </div>
                <div data-status={score.pause > LIMITS.pause ? "bad" : undefined}>
                  <dt>Longest pause</dt>
                  <dd>
                    {time(score.pause)}
                    <small>or less for 95 of 100</small>
                  </dd>
                </div>
                <div>
                  <dt>GPU time</dt>
                  <dd>
                    {percent(score.reading)} and {percent(score.writing)}
                    <small>reading and writing</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <CloudFigure run={run} followed={followed} />
                <RatioFigure settings={settings} good={score.good} onPick={pick} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: splitting prefill and decode" steps={steps} onClose={() => go("split-serving")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="sv-goals">
              <h2 id="sv-goals">
                Serve 20 mixed requests a second: {judged.met.filter(Boolean).length} of {goals.length} goals met
              </h2>
              <ul className="goals">
                {goals.map((g, i) => (
                  <li key={g.text} data-ok={judged.met[i] ? "" : undefined}>
                    <span aria-label={judged.met[i] ? "met" : "not met"}>{judged.met[i] ? "✓" : "✗"}</span>
                    {g.text}
                    <b>{g.now}</b>
                  </li>
                ))}
              </ul>
              <p className="viz-axis-text">
                In time: first token within {LIMITS.first} second, and no pause longer than {LIMITS.pause * 1000} ms. Always tested with the same mixed traffic, four times 20 seconds.
              </p>
            </section>
            <section className="panel" aria-labelledby="sv-paper">
              <h2 id="sv-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>reading</dt>
                <dd>
                  A GPU does 4 × 10¹⁴ operations a second, 16 × 10⁹ per token: 25,000 tokens a second. 8,000 tokens take <b>{whole((8000 / SERVER.compute) * 1000)} ms</b>
                </dd>
                <dt>writing</dt>
                <dd>
                  Each step fetches all 16 GB of weights at 2 TB/s: <b>8 ms</b>, for 1 answer or for many. With 50 chats it is {(stepSeconds(0, 50, 50 * 700) * 1000).toFixed(0)} ms
                </dd>
                <dt>moving</dt>
                <dd>
                  128 KiB per token. 8,000 tokens are 1.05 GB: {time(moveSeconds(8000, 10))} at 10 Gbit/s, <b>{time(moveSeconds(8000, 100))}</b> at 100
                </dd>
                <dt>in practice</dt>
                <dd>Systems send the cache layer by layer while still reading, and change the number of readers with the traffic</dd>
                <dt>simplified</dt>
                <dd>An 8B model, 80 GB per GPU. The first token shows once the cache has arrived. No prompt shares a start with another</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── The GPUs ────────────────────────────────────────────────────────── */

function status(r: Served, now: number): string {
  const name = `a prompt of ${whole(r.prompt)} tokens`;
  if (now < r.arrive) return "before the next request";
  if (now < r.readStart) return `${name} waits`;
  if (now < r.readEnd) return `GPU ${r.reader + 1} reads ${name}`;
  if (now < r.moveStart) return "its cache waits for the link";
  if (now < r.moveEnd) return `its cache goes to GPU ${r.writer + 1}`;
  return `GPU ${r.writer + 1} writes its answer`;
}

const W = 760;
const LEFT = 104;
const RIGHT = 14;
const PITCH = 32;
const BAR = 20;
const TOP = 8;
const GH = TOP + 8 * PITCH + 26;
const xOf = (from: number) => (t: number) => LEFT + ((t - from) / VIEW) * (W - LEFT - RIGHT);

function GpuFigure({ run, design, followed, from, now }: { run: SplitRun; design: SplitDesign; followed: Served; from: number; now: number }) {
  const tip = useTooltip();
  const clip = React.useId();
  const x = xOf(from);
  const y = (gpu: number) => TOP + gpu * PITCH;
  const split = design.split;
  const drawn = React.useMemo(() => {
    const x = xOf(from);
    const paths = { read: "", write: "" };
    const mine: { gpu: number; start: number; end: number }[] = [];
    const steps = run.steps.filter((s) => s.end > from && s.start < from + VIEW);
    for (const s of steps) {
      // Within a step, reading and writing happen together. Its width is shared by what each of them costs.
      const share = s.writes ? s.read / SERVER.compute / (s.end - s.start) : 1;
      const a = Math.max(LEFT, x(s.start));
      const b = Math.min(W - RIGHT, x(s.end));
      const mid = Math.max(a, Math.min(b, x(s.start + (s.end - s.start) * share)));
      const box = (l: number, r: number) => (r - l > 0.1 ? `M${l.toFixed(1)} ${TOP + s.gpu * PITCH}H${r.toFixed(1)}v${BAR}H${l.toFixed(1)}z` : "");
      if (s.read) paths.read += box(a, mid);
      if (s.writes) paths.write += box(mid, b - 0.7);
      if (s.reads.includes(followed.id)) {
        const last = mine.at(-1);
        if (last && s.start - last.end < 1e-6) last.end = s.end;
        else mine.push({ gpu: s.gpu, start: s.start, end: s.end });
      }
    }
    const moves = split ? run.requests.filter((r) => r.moveEnd > from && r.moveStart < from + VIEW) : [];
    return { paths, mine, moves, steps };
  }, [run, followed, from, split]);
  const wayOf = (r: Served) => `M${x(r.moveStart).toFixed(1)} ${y(r.reader) + BAR}L${x(r.moveEnd).toFixed(1)} ${y(r.writer)}`;
  const flying = split ? drawn.moves.filter((r) => r.moveStart <= now && r.moveEnd >= now) : [];
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        What each GPU does <span className="tag">simulated</span>
      </h2>
      <ul className="viz-legend">
        <li data-sv="read">reads a prompt</li>
        <li data-sv="write">writes: one token for each answer</li>
        <li data-sv="move">a cache moves</li>
        <li data-sv="idle">idle</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${GH}`} role="img" aria-label={`${design.gpus} GPUs, ${split ? `${design.readers} read and ${design.gpus - design.readers} write` : "all read and write"}`}>
        <clipPath id={clip}>
          <rect x={LEFT} y={0} width={Math.max(0, x(now) - LEFT)} height={GH} />
        </clipPath>
        {Array.from({ length: design.gpus }, (_, g) => (
          <g key={g}>
            <rect className="sv-track" x={LEFT} y={y(g)} width={W - LEFT - RIGHT} height={BAR} />
            <text className="sv-label" data-on={g === followed.reader || g === followed.writer ? "" : undefined} x={LEFT - 8} y={y(g) + 14} textAnchor="end">
              {split ? (g < design.readers ? "reads" : "writes") : "both"} · {g + 1}
            </text>
          </g>
        ))}
        <g clipPath={`url(#${clip})`}>
          <path className="sv-read" d={drawn.paths.read} />
          <path className="sv-write" d={drawn.paths.write} />
          {drawn.moves.map((r) => (
            <path key={r.id} className="sv-move" data-on={r.id === followed.id ? "" : undefined} d={wayOf(r)} />
          ))}
          {drawn.mine.map((m) => (
            <rect key={m.start} className="sv-followed" x={x(m.start)} y={y(m.gpu) - 1} width={x(Math.min(m.end, from + VIEW)) - x(m.start)} height={BAR + 2} />
          ))}
        </g>
        {flying.map((r) => {
          const f = (now - r.moveStart) / (r.moveEnd - r.moveStart);
          return <rect key={r.id} className="sv-packet" x={x(now) - 5} y={y(r.reader) + BAR + (y(r.writer) - y(r.reader) - BAR) * f - 5} width={10} height={10} />;
        })}
        <Axis height={GH} from={from} now={now} />
        <rect
          className="chart-hit"
          x={LEFT}
          y={TOP}
          width={W - LEFT - RIGHT}
          height={design.gpus * PITCH}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const t = from + ((e.clientX - box.left) / box.width) * VIEW;
            const g = Math.min(design.gpus - 1, Math.floor(((e.clientY - box.top) / box.height) * design.gpus));
            const s = t <= now ? drawn.steps.find((s) => s.gpu === g && s.start <= t && s.end > t) : undefined;
            tip.show(`GPU ${g + 1}: ${t > now ? "not yet" : s ? [s.read ? `reads ${whole(s.read)} tokens` : "", s.writes ? `writes for ${s.writes}` : ""].filter(Boolean).join(", ") + `, ${time(s.end - s.start)}` : "idle"}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">The frame marks one request, followed from its arrival. Orange on a shared GPU means that all its answers wait.</p>
      {tip.node}
    </div>
  );
}

function Axis({ height, from, now }: { height: number; from: number; now: number }) {
  const x = xOf(from);
  return (
    <>
      {[0, 0.4, 0.8, 1.2, 1.6].map((t) => (
        <text key={t} className="chart-tick" x={x(from + t)} y={height - 6} textAnchor={t === 0 ? "start" : t === VIEW ? "end" : "middle"}>
          {t * 1000} ms
        </text>
      ))}
      {now < from + VIEW ? <path className="sv-head" d={`M${x(now)} 2V${height - 20}`} /> : null}
    </>
  );
}

/* ── What people see ─────────────────────────────────────────────────── */

const ROWS = 8;
const LINE = 21;
const SH = 6 + ROWS * LINE + 24;

function ScreenFigure({ run, followed, from, now }: { run: SplitRun; followed: Served; from: number; now: number }) {
  const clip = React.useId();
  const x = xOf(from);
  const shown = React.useMemo(() => {
    const until = from + VIEW;
    const near = run.requests.filter((r) => r.id !== followed.id && r.writer === followed.writer && r.arrive < until - 0.2 && r.tokens.at(-1)! > from + 0.3);
    // Those that write while the followed one is read, and some that come after it.
    const early = near.filter((r) => r.arrive < followed.arrive).slice(-4);
    const late = near.filter((r) => r.arrive >= followed.arrive).slice(0, ROWS - 1 - early.length);
    return [...early, followed, ...late];
  }, [run, followed, from]);
  const paths = React.useMemo(() => {
    const x = xOf(from);
    const until = from + VIEW;
    return shown.map((r, i) => {
      const y = 6 + i * LINE;
      let tokens = "";
      let gaps = "";
      r.tokens.forEach((t, k) => {
        if (t >= from && t <= until) tokens += `M${x(t).toFixed(1)} ${y}h1.4v13h-1.4z`;
        const last = r.tokens[k - 1];
        if (last !== undefined && t - last > LIMITS.pause && t > from && last < until) {
          const [a, b] = [Math.max(LEFT, x(last) + 1.4), Math.min(W - RIGHT, x(t))];
          gaps += `M${a.toFixed(1)} ${y + 4}H${b.toFixed(1)}v5H${a.toFixed(1)}z`;
        }
      });
      const [a, b] = [Math.max(LEFT, x(r.arrive)), Math.min(W - RIGHT, x(r.tokens[0]!))];
      return { id: r.id, y, tokens, gaps, wait: b > a ? { a, b } : null };
    });
  }, [shown, from]);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">What people see in the same moments</h2>
      <ul className="viz-legend">
        <li data-sv="wait">waits for the first token</li>
        <li data-sv="token">a token appears</li>
        <li data-sv="gap">a pause longer than {LIMITS.pause * 1000} ms</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${SH}`} role="img" aria-label={`Up to ${ROWS} people whose answers come from GPU ${followed.writer + 1}`}>
        <clipPath id={clip}>
          <rect x={LEFT} y={0} width={Math.max(0, x(now) - LEFT)} height={SH} />
        </clipPath>
        {paths.map((p, i) => (
          <text key={p.id} className="sv-label" data-on={p.id === followed.id ? "" : undefined} x={LEFT - 8} y={p.y + 10} textAnchor="end">
            {whole(shown[i]!.prompt)} tok
          </text>
        ))}
        <g clipPath={`url(#${clip})`}>
          {paths.map((p) => (
            <g key={p.id}>
              {p.wait ? <rect className="sv-wait" x={p.wait.a} y={p.y} width={p.wait.b - p.wait.a} height={13} /> : null}
              <path className="sv-gap" d={p.gaps} />
              <path className="sv-token" d={p.tokens} />
            </g>
          ))}
        </g>
        <Axis height={SH} from={from} now={now} />
      </svg>
      <p className="viz-axis-text">One row per person, named by the length of the prompt. All get their answers from the same GPU.</p>
    </div>
  );
}

/* ── All requests ────────────────────────────────────────────────────── */

const [CW, CH] = [380, 236];
const C = { left: 50, right: 10, top: 8, bottom: 38 };

const CloudFigure = React.memo(function CloudFigure({ run, followed }: { run: SplitRun; followed: Served }) {
  const x = (s: number) => C.left + (Math.log10(Math.max(0.02, Math.min(50, s)) / 0.02) / Math.log10(50 / 0.02)) * (CW - C.left - C.right);
  const y = (s: number) => CH - C.bottom - (Math.log10(Math.max(0.006, Math.min(20, s)) / 0.006) / Math.log10(20 / 0.006)) * (CH - C.top - C.bottom);
  const dots = React.useMemo(() => {
    const out = { short: "", long: "" };
    for (const r of run.requests) out[isLong(r) ? "long" : "short"] += `M${(x(r.first) - 1.8).toFixed(1)} ${y(r.pause).toFixed(1)}a1.8 1.8 0 1 0 3.6 0a1.8 1.8 0 1 0 -3.6 0`;
    return out;
  }, [run]);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">All requests of 20 seconds</h2>
      <ul className="viz-legend">
        <li data-sv="short">short prompt</li>
        <li data-sv="long">document</li>
        <li data-sv="box">in time</li>
      </ul>
      <svg viewBox={`0 0 ${CW} ${CH}`} role="img" aria-label={`${percent(run.requests.filter(inTime).length / run.requests.length)} of ${run.requests.length} requests are inside both limits`}>
        <rect className="sv-box" x={C.left} y={y(LIMITS.pause)} width={x(LIMITS.first) - C.left} height={CH - C.bottom - y(LIMITS.pause)} />
        {[0.1, 1, 10].map((v) => (
          <g key={v}>
            <text className="chart-tick" x={x(v)} y={CH - C.bottom + 15} textAnchor="middle">
              {time(v).replace(".0", "")}
            </text>
          </g>
        ))}
        {[0.01, 0.1, 1, 10].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${C.left} ${y(v)}H${CW - C.right}`} />
            <text className="chart-tick" x={C.left - 6} y={y(v) + 4} textAnchor="end">
              {time(v).replace(".0", "")}
            </text>
          </g>
        ))}
        <path className="sv-short" d={dots.short} />
        <path className="sv-long" d={dots.long} />
        <circle className="sv-you" cx={x(followed.first)} cy={y(followed.pause)} r={6} />
        <text className="chart-tick" x={(C.left + CW - C.right) / 2} y={CH - 4} textAnchor="middle">
          first token after
        </text>
      </svg>
      <p className="viz-axis-text sv-steady">Up: the longest pause while the answer appears. The ring is the request above. Both scales grow tenfold per mark.</p>
    </div>
  );
});

/* ── Every ratio ─────────────────────────────────────────────────────── */

const RatioFigure = React.memo(function RatioFigure({ settings, good, onPick }: { settings: { readonly design: SplitDesign; readonly load: SplitLoad; readonly seed: number }; good: number; onPick: (readers: number) => void }) {
  const { design, load, seed } = React.useDeferredValue(settings);
  const all = React.useMemo(() => {
    const traffic = makeTraffic(load, SECONDS, seed);
    const share = (d: SplitDesign) => scoreSplit(serveSplit(d, traffic), d.gpus).good;
    return Array.from({ length: design.gpus }, (_, r) => share({ ...design, split: r > 0, readers: Math.max(1, r) }));
    // What is chosen now does not change the bars, only which one is bright.
  }, [design.gpus, design.link, design.chunk, load, seed]);
  const chosen = settings.design.split ? settings.design.readers : 0;
  const step = (CW - C.left - C.right) / 8;
  const y = (v: number) => CH - C.bottom - v * (CH - C.top - 14 - C.bottom);
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">In time, for every ratio</h2>
      <ul className="viz-legend">
        <li data-sv="write">yours</li>
        <li data-sv="short">the same traffic, split in another way</li>
      </ul>
      <svg viewBox={`0 0 ${CW} ${CH}`} role="group" aria-label="Share of requests in time for every number of reading GPUs">
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${C.left} ${y(v)}H${CW - C.right}`} />
            <text className="chart-tick" x={C.left - 6} y={y(v) + 4} textAnchor="end">
              {percent(v)}
            </text>
          </g>
        ))}
        {all.map((v, r) => {
          const value = r === chosen ? good : v;
          const label = r ? `${r} GPUs read, ${all.length - r} write: ${percent(value)} in time` : `shared: ${percent(value)} in time`;
          return (
            <g key={r} className="sv-pick" data-on={r === chosen ? "" : undefined} role="button" tabIndex={0} aria-label={label} onClick={() => onPick(r)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onPick(r))}>
              <rect x={C.left + r * step + 1} y={C.top} width={step - 2} height={CH - C.top - 16} />
              <rect className="sv-bar" x={C.left + r * step + 7} y={y(value)} width={step - 14} height={Math.max(1, y(0) - y(value))} />
              <text className="sv-value" x={C.left + (r + 0.5) * step} y={y(value) - 5} textAnchor="middle">
                {Math.round(value * 100)}
              </text>
              <text className="chart-tick" x={C.left + (r + 0.5) * step} y={CH - C.bottom + 15} textAnchor="middle">
                {r ? `${r}:${all.length - r}` : "shared"}
              </text>
            </g>
          );
        })}
        <text className="chart-tick" x={(C.left + CW - C.right) / 2} y={CH - 4} textAnchor="middle">
          reading : writing
        </text>
      </svg>
      <p className="viz-axis-text sv-steady">Too few readers, and prompts pile up. Too few writers, and answers crawl or caches find no room. Click a bar to choose it.</p>
    </div>
  );
});
