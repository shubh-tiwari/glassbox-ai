import * as React from "react";
import { expertRoom, MOE, moeLoad, moeTestTokens, paramBudget, PARAM_MODELS, softmax, trainMoe, trainPlain, unitWeights, type MoeBalance, type MoeDesign, type MoeSnapshot, type MoeToken } from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { useTooltip } from "../components/Tooltip";
import { PlayerBar, usePlayer } from "../components/motion";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { MOE_STAGE } from "../study/moe";
import { go } from "../study/route";
import "./viz.css";
import "./moe.css";

const OPEN: MoeDesign = { experts: 8, active: 1, room: Infinity, balance: "none" };
const SEED = 2;
const BALANCE: Readonly<Record<MoeBalance, string>> = { none: "Nothing", loss: "Extra loss", nudge: "Nudge" };
const TOKENS = moeTestTokens();
/** An answer this close counts as right in the pictures. */
const CLOSE = 0.3;
const mixtral = paramBudget(PARAM_MODELS["mixtral-8x7b"].design);
const billions = (x: number) => `${(x / 1e9).toFixed(1)} billion`;
const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const two = (x: number) => x.toFixed(2).replace("-", "−");
const same = (a: MoeDesign, b: MoeDesign) => a.experts === b.experts && a.active === b.active && a.room === b.room && a.balance === b.balance;
const roomText = (room: number) => (room === Infinity ? "no limit" : `${room}×`);

export function MoePage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState<MoeDesign>(OPEN);
  const [seed, setSeed] = React.useState(SEED);
  const [token, setToken] = React.useState(0);
  const [expert, setExpert] = React.useState<number | null>(null);
  const change = (patch: Partial<MoeDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));
  const live = React.useDeferredValue(design);
  const shots = React.useMemo(() => trainMoe(live, seed), [live, seed]);
  const small = React.useMemo(() => trainPlain(MOE.units * live.active, seed), [live.active, seed]);
  const large = React.useMemo(() => trainPlain(MOE.units * live.experts, seed), [live.experts, seed]);
  const at = player.t * (shots.length - 1);
  const shot = shots[Math.floor(at)]!;
  const last = shots.at(-1)!;
  const end = moeLoad(last, live.experts);
  const now = moeLoad(shot, live.experts);
  // Between two saved moments of training the router moves in a straight line.
  const ahead = shots[Math.min(shots.length - 1, Math.floor(at) + 1)]!;
  const router = shot.router.map((row, e) => row.map((v, i) => v + (ahead.router[e]![i]! - v) * (at % 1)) as unknown as MoeSnapshot["router"][number]);
  const lit = expert !== null && expert < live.experts ? expert : null;

  const preset = (label: string, d: Partial<MoeDesign>) => {
    const goal = { ...OPEN, ...d };
    return { label, run: () => (setDesign(goal), setSeed(SEED), player.show(0, 1)), on: same(design, goal) && seed === SEED };
  };
  const look = (label: string, t: number, d: Partial<MoeDesign>) => {
    const goal = { ...OPEN, ...d };
    return { label, run: () => (setDesign(goal), setSeed(SEED), player.seek(t)), on: same(design, goal) && seed === SEED && player.t === t };
  };

  const idle = end.sent.filter((n) => n === 0).length;
  const each = unitWeights(MOE.units);
  const goals = [
    { text: "error at most 6%", now: pct(last.error), ok: last.error <= 0.06 },
    { text: "a token uses at most a quarter of the weights", now: pct(live.active / live.experts, 0), ok: live.active / live.experts <= 0.25 },
    { text: "the busiest expert gets at most 1.25 times its share", now: `${two(end.busiest)}×`, ok: end.busiest <= 1.25 },
    { text: "at most 2% of requests turned away", now: pct(end.dropped), ok: end.dropped <= 0.02 },
  ];

  const steps: LessonStep[] = [
    {
      title: "Many specialists, two at work",
      body: (
        <>
          <p>Every dot is a token. There are eight kinds, and each kind follows a rule of its own that the layer has to learn.</p>
          <p>
            A <b>mixture of experts</b> keeps eight small networks. For each token a <b>router</b> picks two of them, and the other six do nothing. So the layer can know a lot and still be cheap to run.
          </p>
        </>
      ),
      tries: [preset("Train it", { active: 2, balance: "nudge" }), preset("Half the experts", { experts: 4, active: 2, balance: "nudge" })],
      watch: "The error falls to 2.8%, with a quarter of the weights at work per token. One ordinary network that does the same work per token stops at 16.7%. With only four experts there is less to know: 8.0%.",
    },
    {
      title: "The router learns who knows what",
      body: (
        <>
          <p>The router gives every expert a score for the token, takes the best two, and adds up their answers, weighted by the scores.</p>
          <p>Nobody tells it which expert should do what. If an expert happens to be a little better at some tokens, it gets more of them, and so it gets better at them. Territories appear on the map.</p>
        </>
      ),
      tries: [look("Before training", 0, { active: 2, balance: "nudge" }), look("After", 1, { active: 2, balance: "nudge" })],
      watch: "Click a dot on the map, then compare its route before and after. The two experts it uses now give answers that add up to nearly the right one.",
    },
    {
      title: "The rich get richer",
      body: (
        <>
          <p>The same loop has a dark side. An expert that is picked often learns fast, so it is picked even more. One that is never picked never learns anything.</p>
          <p>
            This is <b>collapse</b>: you pay for eight experts and use a few. And in a real model the experts sit on different GPUs, so everyone waits for the busiest one.
          </p>
        </>
      ),
      tries: [preset("1 expert per token", {}), preset("2 per token", { active: 2 })],
      watch: "With one expert per token, 5 of 8 never get a token and the busiest has 5.75 times its share. With two, 3 of 8 still get nothing.",
    },
    {
      title: "An expert has limited room",
      body: (
        <>
          <p>
            A GPU reserves space for each expert before it knows who will come. With a room of 1.25×, an expert takes a quarter more than an even share. The rest is <b>turned away</b>: that expert adds nothing for them.
          </p>
          <p>The token still moves on through the skip connection, only without the help it needed. With a collapsed router, that is most of them.</p>
        </>
      ),
      tries: [preset("No limit", {}), preset("Room 2×", { room: 2 }), preset("Room 1.25×", { room: 1.25 })],
      watch: "Without a limit the error is 8.5%. With room for 2× the share, 47% are turned away. With 1.25× it is 66%, and the error is 77%: the layer has learned almost nothing.",
    },
    {
      title: "Keep everyone busy",
      body: (
        <>
          <p>
            One cure is an <b>extra loss</b> that grows when popular experts get even more. It works, but it pulls against the real goal.
          </p>
          <p>
            The other is a <b>nudge</b>: after each step, an expert with too few tokens gets a small bonus on its score, one with too many gets a penalty. It only changes who is chosen, not how much an answer counts. DeepSeek-V3 does this.
          </p>
        </>
      ),
      tries: [preset("Extra loss", { room: 1.25, balance: "loss" }), preset("Nudge", { room: 1.25, balance: "nudge" }), preset("Nudge, 2 per token", { active: 2, room: 1.25, balance: "nudge" })],
      watch: "All with room 1.25×: the extra loss still turns 28% away here, the nudge 4%. With a second expert per token nobody is turned away, and the error is 5.2%.",
    },
  ];

  return (
    <VisualizerPage
      route="mixture-of-experts"
      tab={tab}
      name="Mixture of experts"
      title="Know a lot, use a little."
      lede="A router learns to send each token to the few experts that can handle it. Left alone, it picks favourites. Watch them take over, then stop them."
      code={{
        title: "Router, capacity and balancing, in NumPy",
        body: (
          <>
            <code>route</code> picks the experts, <code>admit</code> turns away what does not fit, <code>moe</code> runs only the chosen experts, and <code>extra_loss</code> and <code>nudge</code> keep the load even. This is the
            reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.mixtureOfExperts}
      questions={MOE_STAGE.questions}
      compute={MOE_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The layer">
              <Slider label="Experts" value={design.experts} min={4} max={12} step={2} onChange={(experts) => change({ experts })} />
              <Segmented label="Experts per token" value={design.active} options={[1, 2, 3].map((value) => ({ value, label: String(value) }))} onChange={(active) => change({ active })} />
              <Segmented label="Room at each expert" value={String(design.room)} options={[1, 1.25, 2, Infinity].map((room) => ({ value: String(room), label: room === Infinity ? "∞" : roomText(room), title: room === Infinity ? "No limit" : `${room} times an even share` }))} onChange={(room) => change({ room: Number(room) })} />
              <Segmented label="Keep them equally busy with" value={design.balance} options={(Object.keys(BALANCE) as MoeBalance[]).map((value) => ({ value, label: BALANCE[value] }))} onChange={(balance) => change({ balance })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), player.show(0, 1))}>
                  New start
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setSeed(SEED), setExpert(null), setToken(0), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="The layer while it trains">
              <PlayerBar player={player} label="Train the layer">
                Step <b>{shot.step}</b> of {MOE.steps} · error <b>{pct(shot.error)}</b>, busiest expert <b>{two(now.busiest)}×</b> its share
              </PlayerBar>
              <TerritoryFigure design={live} shot={shot} router={router} token={token} onToken={setToken} lit={lit} onExpert={(e) => setExpert(e === lit ? null : e)} />
              <div className="viz-pair">
                <ErrorChart shots={shots} small={small} large={large} step={at * MOE.every} design={live} />
                <RouteFigure design={live} shot={shot} token={token} onToken={setToken} />
              </div>
              <dl className="viz-stats">
                <div data-status={last.error > 0.2 ? "bad" : undefined}>
                  <dt>Error when trained</dt>
                  <dd>
                    {pct(last.error)}
                    <small>100% is always saying the average</small>
                  </dd>
                </div>
                <div>
                  <dt>Weights used per token</dt>
                  <dd>
                    {live.active * each} of {live.experts * each}
                    <small>{pct(live.active / live.experts, 0)} of the experts</small>
                  </dd>
                </div>
                <div data-status={end.busiest > 2 ? "bad" : undefined}>
                  <dt>Busiest expert</dt>
                  <dd>
                    {two(end.busiest)}× its share
                    <small>{idle ? `${idle} of ${live.experts} get nothing` : "every expert has work"}</small>
                  </dd>
                </div>
                <div data-status={end.dropped > 0.05 ? "bad" : undefined}>
                  <dt>Turned away</dt>
                  <dd>
                    {pct(end.dropped)}
                    <small>of requests to an expert</small>
                  </dd>
                </div>
              </dl>
            </section>

            {learning ? <Lesson label="Lesson: mixture of experts" steps={steps} onClose={() => go("mixture-of-experts")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="moe-goals">
              <h2 id="moe-goals">
                Put everyone to work: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">When it passes, press New start a few times. A design that needs luck is not a design.</p>
            </section>
            <section className="panel" aria-labelledby="moe-paper">
              <h2 id="moe-paper">
                Size it on paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>memory</dt>
                <dd>
                  All {live.experts} experts must be loaded: {live.experts} × {each} = <b>{live.experts * each} weights</b>
                </dd>
                <dt>work</dt>
                <dd>
                  One token uses {live.active} × {each} = <b>{live.active * each} weights</b>
                </dd>
                <dt>room</dt>
                <dd>
                  {live.room === Infinity
                    ? "No limit: an expert must be ready for every token at once"
                    : `${TOKENS.length} tokens × ${live.active} ÷ ${live.experts} experts × ${live.room} = ${expertRoom(TOKENS.length, live.active, live.experts, live.room)} places at each, rounded up`}
                </dd>
                <dt>waiting</dt>
                <dd>With one expert per GPU, the step ends when the busiest is done: {two(end.busiest)} times as long as with an even load</dd>
                <dt>real size</dt>
                <dd>
                  Mixtral 8x7B stores <b>{billions(mixtral.total)}</b> weights and uses <b>{billions(mixtral.used)}</b> for a token: 2 of 8 experts in each layer
                </dd>
                <dt>simplified</dt>
                <dd>Tokens are points in a plane, and there is one layer. The router, the training and the balancing are real</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

const button = (run: () => void) => ({
  role: "button",
  tabIndex: 0,
  onClick: run,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      run();
    }
  },
});
const right = (shot: MoeSnapshot, i: number) => Math.abs(shot.answers[i]! - TOKENS[i]!.y) <= CLOSE;

/* ── The map of tokens, and the line in front of every expert ────────── */

const SIDE = 312;
const SPAN = 1.15;
const CELLS = 52;
const px = (v: number) => ((v + SPAN) / (2 * SPAN)) * SIDE;
const py = (v: number) => SIDE - px(v);

function TerritoryFigure({ design, shot, router, token, onToken, lit, onExpert }: { design: MoeDesign; shot: MoeSnapshot; router: MoeSnapshot["router"]; token: number; onToken: (i: number) => void; lit: number | null; onExpert: (e: number) => void }) {
  const tip = useTooltip();
  // The first choice of the router at every place on the map.
  const { borders, areas, mine } = React.useMemo(() => {
    const cell = SIDE / CELLS;
    const best = Array.from({ length: CELLS * CELLS }, (_, i) => {
      const x = (((i % CELLS) + 0.5) / CELLS) * 2 * SPAN - SPAN;
      const y = SPAN - ((Math.floor(i / CELLS) + 0.5) / CELLS) * 2 * SPAN;
      let top = 0;
      let most = -Infinity;
      router.forEach((r, e) => {
        const s = r[0] * x + r[1] * y + r[2];
        if (s > most) [most, top] = [s, e];
      });
      return top;
    });
    let borders = "";
    let mine = "";
    const sums = router.map(() => ({ n: 0, x: 0, y: 0 }));
    best.forEach((e, i) => {
      const [cx, cy] = [i % CELLS, Math.floor(i / CELLS)];
      if (cx < CELLS - 1 && best[i + 1] !== e) borders += `M${(cx + 1) * cell} ${cy * cell}v${cell}`;
      if (cy < CELLS - 1 && best[i + CELLS] !== e) borders += `M${cx * cell} ${(cy + 1) * cell}h${cell}`;
      if (e === lit) mine += `M${cx * cell} ${cy * cell}h${cell}v${cell}h${-cell}z`;
      const s = sums[e]!;
      s.n++;
      s.x += (cx + 0.5) * cell;
      s.y += (cy + 0.5) * cell;
    });
    return { borders, mine, areas: sums.map((s) => ({ share: s.n / best.length, x: s.x / s.n, y: s.y / s.n })) };
  }, [router, lit]);

  const LEFT = 352;
  const WIDTH = 408;
  const column = WIDTH / design.experts;
  const across = Math.max(2, Math.floor((column - 8) / 8));
  const FLOOR = 280;
  const room = expertRoom(TOKENS.length, design.active, design.experts, design.room);
  const lines = Array.from({ length: design.experts }, () => ({ taken: [] as number[], away: [] as number[] }));
  shot.chosen.forEach((list, i) => list.forEach((e, k) => (shot.kept[i]![k] ? lines[e]!.taken : lines[e]!.away).push(i)));
  const longest = Math.max(...lines.map((l) => l.taken.length + l.away.length));
  const pitch = Math.min(8, 250 / Math.ceil(longest / across));
  const place = (e: number, n: number) => ({ x: LEFT + e * column + 4 + (n % across) * 8, y: FLOOR - (Math.floor(n / across) + 1) * pitch });
  const limit = FLOOR - Math.ceil(room / across) * pitch - 1;
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        Who handles which token <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        <li data-key="weights">answered well</li>
        <li data-key="kv">answered badly</li>
        <li data-moe="away">turned away</li>
      </ul>
      <svg viewBox="-1 -1 764 314" role="group" aria-label={`${TOKENS.length} tokens and ${design.experts} experts at step ${shot.step}. ${lines.map((l, e) => `Expert ${e + 1}: ${l.taken.length} tokens, ${l.away.length} turned away`).join(". ")}.`}>
        <rect className="moe-map" x={0} y={0} width={SIDE} height={SIDE} />
        {mine ? <path className="moe-mine" d={mine} /> : null}
        <path className="moe-border" d={borders} />
        {TOKENS.map((t, i) => {
          const refused = !shot.kept[i]!.some(Boolean);
          return (
            <g key={i} className="moe-token" data-ok={right(shot, i) ? "" : undefined} data-away={refused ? "" : undefined} data-on={i === token ? "" : undefined} data-dim={lit !== null && !shot.chosen[i]!.includes(lit) ? "" : undefined} onClick={() => onToken(i)} onPointerMove={tip.show(tokenText(shot, i))} onPointerLeave={tip.hide}>
              <circle cx={px(t.x[0])} cy={py(t.x[1])} r={i === token ? 7 : 4.5} />
            </g>
          );
        })}
        {areas.map((a, e) =>
          a.share > 0.012 ? (
            <text key={e} className="moe-number" data-on={e === lit ? "" : undefined} x={a.x} y={a.y + 7} textAnchor="middle">
              {e + 1}
            </text>
          ) : null,
        )}
        {lines.map((line, e) => (
          <g key={e} className="moe-expert" data-on={e === lit ? "" : undefined} aria-pressed={e === lit} aria-label={`Expert ${e + 1}: ${line.taken.length} tokens, ${line.away.length} turned away. Show its territory`} {...button(() => onExpert(e))} onPointerMove={tip.show(`Expert ${e + 1}: ${line.taken.length} tokens${line.away.length ? `, ${line.away.length} turned away` : ""}`)} onPointerLeave={tip.hide}>
            <rect className="moe-column" x={LEFT + e * column + 1} y={4} width={column - 3} height={FLOOR + 26 - 4} />
            {[...line.taken, ...line.away].map((i, n) => {
              const { x, y } = place(e, n);
              return <rect key={i} className="moe-square" data-away={n >= line.taken.length ? "" : undefined} data-bad={right(shot, i) ? undefined : ""} data-on={i === token ? "" : undefined} x={x} y={y} width={6.5} height={Math.max(2, pitch - 1.5)} />;
            })}
            <text className="moe-name" x={LEFT + (e + 0.5) * column - 0.5} y={FLOOR + 18} textAnchor="middle">
              {e + 1}
            </text>
          </g>
        ))}
        <path className="moe-floor" d={`M${LEFT} ${FLOOR} H${LEFT + WIDTH}`} />
        {room !== Infinity && limit > 4 ? (
          <g>
            <path className="moe-limit" d={`M${LEFT} ${limit} H${LEFT + WIDTH}`} />
            <text className="chart-ref-text moe-room" x={LEFT + WIDTH - 8} y={20} textAnchor="end">
              dashed line: room for {room}
            </text>
          </g>
        ) : null}
      </svg>
      <p className="viz-axis-text" data-steady="">
        Left: each area shows the router's first choice there. Right: every square is a token in line for that expert{design.active > 1 ? `, and each token stands in ${design.active} lines` : ""}. Click an expert to see its area, or a dot to follow it.
      </p>
      {tip.node}
    </div>
  );
}

function tokenText(shot: MoeSnapshot, i: number): string {
  const list = shot.chosen[i]!.map((e, k) => `${e + 1}${shot.kept[i]![k] ? "" : " (full)"}`).join(" and ");
  return `Expert ${list}: says ${two(shot.answers[i]!)}, should be ${two(TOKENS[i]!.y)}`;
}

/* ── Error while it trains, against ordinary networks ────────────────── */

function ErrorChart({ shots, small, large, step, design }: { shots: readonly MoeSnapshot[]; small: readonly { step: number; error: number }[]; large: readonly { step: number; error: number }[]; step: number; design: MoeDesign }) {
  const tip = useTooltip();
  const [W, H] = [370, 236];
  const M = { left: 42, right: 14, top: 12, bottom: 32 };
  const x = (s: number) => M.left + (s / MOE.steps) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - Math.min(1, v) * (H - M.top - M.bottom);
  const line = (list: readonly { step: number; error: number }[]) => list.map((s, i) => `${i ? "L" : "M"}${x(s.step).toFixed(1)} ${y(s.error).toFixed(1)}`).join(" ");
  const id = React.useId();
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">Error while it trains</h2>
      <ul className="viz-legend moe-legend">
        <li data-key="weights">these experts</li>
        <li data-moe="small">one network, same work per token</li>
        <li data-moe="large">one network, as large as all experts</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Error after training: experts ${pct(shots.at(-1)!.error)}, one network with the same work per token ${pct(small.at(-1)!.error)}, one as large as all experts ${pct(large.at(-1)!.error)}`}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)} H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 7} y={y(v) + 4} textAnchor="end">
              {pct(v, 0)}
            </text>
          </g>
        ))}
        {[0, 200, 400, 600].map((s) => (
          <text key={s} className="chart-tick" x={x(s)} y={H - M.bottom + 17} textAnchor={s === 600 ? "end" : "middle"}>
            {s === 600 ? "600 steps" : s}
          </text>
        ))}
        <clipPath id={id}>
          <rect x={0} y={0} width={x(step) + 1} height={H} />
        </clipPath>
        <g clipPath={`url(#${id})`}>
          <path className="moe-plain" d={line(small)} />
          <path className="moe-plain" data-large="" d={line(large)} />
          <path className="chart-line" data-series="1" d={line(shots)} />
        </g>
        <rect
          className="chart-hit"
          x={M.left}
          y={M.top}
          width={W - M.left - M.right}
          height={H - M.top - M.bottom}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const i = Math.min(shots.length - 1, Math.floor(step / MOE.every), Math.max(0, Math.round(((e.clientX - box.left) / box.width) * (shots.length - 1))));
            tip.show(`Step ${shots[i]!.step}: experts ${pct(shots[i]!.error)}, same work ${pct(small[i]!.error)}, same size ${pct(large[i]!.error)}`)(e);
          }}
          onPointerLeave={tip.hide}
        />
      </svg>
      <p className="viz-axis-text">
        {MOE.units * design.active} units work on a token here, and in the dashed network. The dotted one uses all {MOE.units * design.experts}, every time.
      </p>
      {tip.node}
    </div>
  );
}

/* ── One token's way through the router ──────────────────────────────── */

function RouteFigure({ design, shot, token, onToken }: { design: MoeDesign; shot: MoeSnapshot; token: number; onToken: (i: number) => void }) {
  const t: MoeToken = TOKENS[token]!;
  const odds = softmax(shot.router.map((r) => r[0] * t.x[0] + r[1] * t.x[1] + r[2]));
  const chosen = shot.chosen[token]!;
  const move = (by: number) => onToken((token + by + TOKENS.length) % TOKENS.length);
  return (
    <div className="viz-figure">
      <div className="wire-nav moe-nav">
        <h2 className="viz-figure-title">One token's route</h2>
        <button type="button" className="try" aria-label="Previous token" onClick={() => move(-1)}>
          ←
        </button>
        <button type="button" className="try" aria-label="Next token" onClick={() => move(1)}>
          →
        </button>
      </div>
      <ul className="moe-route" style={{ height: 12 * 21 }}>
        {odds.map((o, e) => {
          const k = chosen.indexOf(e);
          return (
            <li key={e} data-on={k >= 0 ? "" : undefined}>
              <span>{e + 1}</span>
              <span className="prob-track">
                <span className="moe-odds" style={{ width: `${o * 100}%` }} />
              </span>
              <span>{pct(o, 0)}</span>
              <span>{k < 0 ? "" : shot.kept[token]![k] ? `says ${two(shot.said[token]![k]!)}` : "full"}</span>
            </li>
          );
        })}
      </ul>
      <p className="moe-sum">
        {chosen.map((e, k) => (
          <React.Fragment key={e}>
            {k ? " + " : ""}
            {two(shot.weight[token]![k]!)} × {two(shot.said[token]![k]!).replace(/^(−.*)$/, "($1)")}
          </React.Fragment>
        ))}{" "}
        = <b>{two(shot.answers[token]!)}</b>
        <br />
        should be <b>{two(t.y)}</b>
      </p>
      <p className="viz-axis-text">Bars: the router's odds{design.balance === "nudge" ? ", nudge included" : ""}. Only the top {design.active === 1 ? "expert runs" : `${design.active} experts run`}.</p>
    </div>
  );
}
