import * as React from "react";
import {
  ANIMALS,
  ANSWERS,
  bestHump,
  BEST_SHARE,
  BLIND_SPOT,
  classOf,
  distill,
  LABELLED,
  mlpLogits,
  shareRight,
  SNAPSHOTS,
  soften,
  STUDENT_STEPS,
  studentParameters,
  STUDENTS,
  studentScore,
  teacherNet,
  TEACHER_PARAMETERS,
  trueChances,
  TWO_KINDS,
  type DistillDesign,
  type DistillRun,
  type KlDirection,
  type LearnsFrom,
  type PlanePoint,
  type TeacherKind,
} from "@glassbox/inference-core";
import { Segmented, Slider } from "../components/controls";
import { Lesson, type LessonStep } from "../components/Lesson";
import { PlayerBar, useEased, usePlayer } from "../components/motion";
import { useTooltip } from "../components/Tooltip";
import { VisualizerPage } from "../components/VisualizerPage";
import { EXERCISES } from "../practice-files";
import { DISTILLATION_STAGE } from "../study/distillation";
import { go } from "../study/route";
import "./viz.css";
import "./distillation.css";

const OPEN: DistillDesign = { teacher: "careful", from: "labels", temperature: 8, extra: 800, truth: 0, neurons: 24 };
/** What the lesson starts from. */
const PLAIN: DistillDesign = { teacher: "careful", from: "chances", temperature: 1, extra: 0, truth: 0, neurons: 12 };
const FROM: Readonly<Record<LearnsFrom, string>> = { labels: "Labels", choice: "Its choice", chances: "Its chances" };
const TEACHERS: Readonly<Record<TeacherKind, string>> = { careful: "Well taught", biased: "Blind spot" };
const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
/** Settings that change nothing are left out, so that equal students are trained only once. */
const plain = (d: DistillDesign): DistillDesign => (d.from === "labels" ? { ...d, teacher: "careful", temperature: 1, extra: 0, truth: 0 } : d.from === "choice" ? { ...d, temperature: 1 } : d);
const same = (a: DistillDesign, b: DistillDesign) => (Object.keys(a) as (keyof DistillDesign)[]).every((k) => a[k] === b[k]);
const mean = (v: readonly number[]) => v.reduce((s, x) => s + x, 0) / v.length;
const teacherShare: Partial<Record<TeacherKind, number>> = {};
const teacherRight = (kind: TeacherKind) => (teacherShare[kind] ??= shareRight((at) => classOf(teacherNet(kind), at)));

/** Twelve students for each teacher, trained one at a time, so that the page stays quick. */
const trained = new Map<string, number>();
function useStudents(design: DistillDesign): Readonly<Record<TeacherKind, readonly number[]>> {
  const [, redraw] = React.useReducer((n: number) => n + 1, 0);
  const keyOf = (teacher: TeacherKind, seed: number) => JSON.stringify([plain({ ...design, teacher }), seed]);
  const list = (teacher: TeacherKind) => {
    const out: number[] = [];
    for (let seed = 0; seed < STUDENTS; seed++) {
      const score = trained.get(keyOf(teacher, seed));
      if (score === undefined) break;
      out.push(score);
    }
    return out;
  };
  const key = keyOf("careful", 0) + keyOf("biased", 0);
  React.useEffect(() => {
    let timer = 0;
    const next = () => {
      for (const teacher of ["careful", "biased"] as const)
        for (let seed = 0; seed < STUDENTS; seed++) {
          const k = keyOf(teacher, seed);
          if (trained.has(k)) continue;
          trained.set(k, studentScore(plain({ ...design, teacher }), seed));
          redraw();
          timer = window.setTimeout(next, 20);
          return;
        }
    };
    timer = window.setTimeout(next, 120);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { careful: list("careful"), biased: list("biased") };
}

export function DistillationPage({ tab }: { tab: string | null }) {
  const player = usePlayer(12);
  const [design, setDesign] = React.useState<DistillDesign>(OPEN);
  const [seed, setSeed] = React.useState(0);
  const [picked, setPicked] = React.useState<PlanePoint | null>(null);
  const [direction, setDirection] = React.useState<KlDirection>("cover");
  const change = (patch: Partial<DistillDesign>) => (player.finish(), setDesign((d) => ({ ...d, ...patch })));

  const later = React.useDeferredValue(design);
  const run = React.useMemo(() => distill(plain(later), seed), [later, seed]);
  const stage = player.t * SNAPSHOTS;
  const shot = Math.floor(stage);
  const pick = picked ?? run.labelled[0]!.at;
  const students = useStudents(design);
  const alone = design.from === "labels";
  const mine = students[design.teacher];
  const [ready, average] = [mine.length === STUDENTS, mean(mine)];

  const preset = (label: string, patch: Partial<DistillDesign>, kl: KlDirection | null = null) => {
    const goal = { ...PLAIN, ...patch };
    return {
      label,
      run: () => (setDesign(goal), setSeed(0), setPicked(null), kl && setDirection(kl), player.show(0, 1)),
      on: same(design, goal) && seed === 0 && (kl === null || kl === direction),
    };
  };

  const both = students.careful.length === STUDENTS && students.biased.length === STUDENTS;
  const [good, spotted] = both ? [mean(students.careful), mean(students.biased)] : [null, null];
  const size = studentParameters(design.neurons);
  const asked = alone ? 0 : design.extra;
  const goals = [
    { text: "83.7% right on average, with the well taught teacher", now: good === null ? "…" : pct(good, 1), ok: good !== null && good >= 0.837 },
    { text: "79% right, with the one that has a blind spot", now: spotted === null ? "…" : pct(spotted, 1), ok: spotted !== null && spotted >= 0.79 },
    { text: `at most 60 parameters, a twelfth of the teacher's`, now: String(size), ok: size <= 60 },
    { text: "at most 200 extra questions to the teacher", now: String(asked), ok: asked <= 200 },
  ];

  const steps: LessonStep[] = [
    {
      title: "A label says one word",
      body: (
        <>
          <p>A small network has {LABELLED} animals with a label. The animals overlap, so some labels are misleading, and the student cannot know which.</p>
          <p>
            A large network, the <b>teacher</b>, has seen 900. Let it answer for the same {LABELLED} animals, and the student learns from that instead. This is <b>distillation</b>.
          </p>
        </>
      ),
      tries: [preset("The labels", { from: "labels" }), preset("The teacher's choice", { from: "choice" }), preset("All its chances", {})],
      watch: "Mean of 12 students: 73.1% right with the labels, 78.6% with the teacher's choice, 80.9% with its chances. Same animals, same student.",
    },
    {
      title: "Nearly right is worth knowing",
      body: (
        <>
          <p>This teacher is very sure of itself, as large networks often are. For the marked cat it says 100% cat, so its chances say hardly more than a label.</p>
          <p>
            A <b>temperature</b> above 1 divides its scores before they become chances. Now you see what else it could have been. The student is softened in the same way while it learns, and not afterwards.
          </p>
        </>
      ),
      tries: [preset("Temperature 1", {}), preset("Temperature 4", { temperature: 4 })],
      watch: "Look at “One animal”: 100% cat becomes 80% cat and 20% dog, but 0% fox. The mean of 12 students goes from 80.9% to 83.0%.",
    },
    {
      title: "Questions cost almost nothing",
      body: (
        <>
          <p>Labels need people. The teacher needs none, so ask it about animals that nobody has labelled. The small dots on the map are such questions.</p>
          <p>With many of them, the student gets as good as its teacher, though it has a tenth of the size. More than that is not to be had: the animals really do overlap.</p>
        </>
      ),
      tries: [preset("50 more", { extra: 50 }), preset("800 more", { extra: 800 }), preset("800, its choice only", { extra: 800, from: "choice" })],
      watch: "Mean of 12 students: 84.8% with 50 more, 85.7% with 800. The teacher has 85.6%. With 800 questions its choice alone is nearly enough: 85.4%.",
    },
    {
      title: "It learns the mistakes too",
      body: (
        <>
          <p>This teacher was taught wrongly: foxes inside the red circle were called dogs. The student agrees with it, and so it is wrong in the same place.</p>
          <p>If you only compare the student with its teacher, everything looks fine. True labels show the problem, and mixing them into the training helps. But too much of {LABELLED} labels brings back the first lesson.</p>
        </>
      ),
      tries: [preset("Teacher only", { teacher: "biased", extra: 800 }), preset("90% true labels", { teacher: "biased", extra: 800, truth: 0.9 }), preset("90%, good teacher", { extra: 800, truth: 0.9 })],
      watch: "With the teacher only, this student agrees with it 98% of the time, and the mean is 76.9% right. With 90% true labels it is 79.6%. But with a good teacher, the same mix costs you: 82.5% instead of 85.7%.",
    },
    {
      title: "When it cannot do everything",
      body: (
        <>
          <p>Three neurons are too few for this map, whatever the teacher says. What should a student leave out?</p>
          <p>Language models have the same problem. If the teacher answers “walk” or “take the bus”, a student that must cover both also says things in between, which nobody would. Turn the comparison around, and it does one of them well.</p>
        </>
      ),
      tries: [preset("Cover all", { neurons: 3, extra: 800 }, "cover"), preset("Pick one", { neurons: 3, extra: 800 }, "pick")],
      watch: "@HUMP",
    },
  ];
  const [cover, one] = [bestHump("cover"), bestHump("pick")];
  steps[4] = { ...steps[4]!, watch: `The mean falls to 76.6%. Below, covering both puts ${pct(cover.between)} of the answers where the teacher has almost none. Picking one brings that to ${pct(one.between)}, but it never takes the bus, which are ${pct(one.missed)} of the teacher's answers.` };

  return (
    <VisualizerPage
      route="distillation"
      tab={tab}
      name="Distillation"
      title="Small, but well taught."
      lede="A large network knows cats, foxes and dogs apart. Teach a small one with its answers, and find out what gets passed on."
      code={{
        title: "Distillation, in NumPy",
        body: (
          <>
            <code>soften</code> applies the temperature, <code>distill_loss</code> mixes true labels with the teacher&apos;s chances, <code>train_student</code> uses both, and <code>answer_loss</code> does the same for every token of a language
            model. This is the reference answer to the exercise in the Practice tab, so try that first if you want to write it yourself.
          </>
        ),
      }}
      exercise={EXERCISES.distillation}
      questions={DISTILLATION_STAGE.questions}
      compute={DISTILLATION_STAGE.compute}
    >
      {(learning) => (
        <>
          <div className="lab" data-learning={learning ? "" : undefined}>
            <aside className="panel controls" aria-label="The lessons">
              <Segmented label="The student learns from" value={design.from} options={(Object.keys(FROM) as LearnsFrom[]).map((value) => ({ value, label: FROM[value], title: { labels: "Only the labels", choice: "The teacher's favourite answer", chances: "The teacher's chances for all three" }[value] }))} onChange={(from) => change({ from })} />
              <Segmented label="Teacher" value={design.teacher} options={(Object.keys(TEACHERS) as TeacherKind[]).map((value) => ({ value, label: TEACHERS[value], disabled: alone }))} onChange={(teacher) => change({ teacher })} />
              <Slider label="Temperature" value={design.temperature} min={1} max={10} onChange={(temperature) => change({ temperature })} hint={design.from === "chances" ? "For teacher and student, while it learns." : "Only for its chances."} />
              <Segmented label="Extra animals, without label" value={design.extra} options={[0, 50, 200, 800].map((value) => ({ value, label: String(value), disabled: alone }))} onChange={(extra) => change({ extra })} />
              <Slider label="Share of true labels" value={design.truth} min={0} max={0.9} step={0.1} display={alone ? "100%" : pct(design.truth)} onChange={(truth) => change({ truth })} hint={alone ? "Nothing else to learn from." : `Of the loss. There are ${LABELLED} labels.`} />
              <Segmented label="Neurons of the student" value={design.neurons} options={[3, 5, 8, 12, 24].map((value) => ({ value, label: String(value) }))} onChange={(neurons) => change({ neurons })} />
              <div className="tries">
                <button type="button" className="try" onClick={() => (setSeed((s) => s + 1), setPicked(null), player.show(0, 1))}>
                  New animals
                </button>
                <button type="button" className="try" onClick={() => (setDesign(OPEN), setSeed(0), setPicked(null), setDirection("cover"), player.show(0, 1))}>
                  Reset
                </button>
              </div>
            </aside>

            <section className="viz-main" aria-label="Teacher and student">
              <PlayerBar player={player} label="Training the student">
                Training step {Math.round(player.t * STUDENT_STEPS)} of {STUDENT_STEPS}: <b>{pct(run.right[shot]!)} right</b> on new animals
              </PlayerBar>
              <MapFigure design={design} run={run} shot={shot} pick={pick} onPick={setPicked} />
              <dl className="viz-stats">
                <div>
                  <dt>This student, right</dt>
                  <dd>
                    {pct(run.right.at(-1)!)}
                    <small>the best possible is {pct(BEST_SHARE)}</small>
                  </dd>
                </div>
                <div>
                  <dt>Mean of {STUDENTS} students</dt>
                  <dd>
                    {ready ? pct(average, 1) : "…"}
                    <small>{ready ? "other labels, another start" : `training number ${mine.length + 1}`}</small>
                  </dd>
                </div>
                <div>
                  <dt>Agrees with the teacher</dt>
                  <dd>
                    {pct(run.agrees.at(-1)!)}
                    <small>{alone ? "which it never asked" : `itself ${pct(teacherRight(design.teacher), 1)} right`}</small>
                  </dd>
                </div>
                <div>
                  <dt>Parameters</dt>
                  <dd>
                    {size}
                    <small>the teacher has {TEACHER_PARAMETERS}</small>
                  </dd>
                </div>
              </dl>
              <div className="viz-pair">
                <SeesFigure design={design} run={run} shot={shot} pick={pick} />
                <ProgressChart design={design} run={run} stage={stage} />
              </div>
              <div className="viz-pair">
                <StudentsChart students={students} seed={seed} teacher={alone ? null : design.teacher} />
                <KindsFigure direction={direction} onDirection={setDirection} />
              </div>
            </section>

            {learning ? <Lesson label="Lesson: distillation" steps={steps} onClose={() => go("distillation")} /> : null}
          </div>
          <div className="below">
            <section className="panel" aria-labelledby="di-goals">
              <h2 id="di-goals">
                Good with either teacher: {goals.filter((g) => g.ok).length} of {goals.length} goals met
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
              <p className="viz-axis-text">You do not know which teacher you will get, so the same settings are tested with both, {STUDENTS} students each.</p>
            </section>
            <section className="panel" aria-labelledby="di-paper">
              <h2 id="di-paper">
                On paper <span className="tag">calculated</span>
              </h2>
              <dl className="viz-facts">
                <dt>softer</dt>
                <dd>
                  Scores 6 and 2: at temperature 1 the second gets {pct(1 / (1 + Math.exp(4)), 1)}, at temperature 4 <b>{pct(1 / (1 + Math.E), 1)}</b>
                </dd>
                <dt>T²</dt>
                <dd>Softening shrinks the slopes by T². The loss is multiplied by T², or true labels would win at every high temperature</dd>
                <dt>in text</dt>
                <dd>One label is one token. The teacher&apos;s chances are 128,000 numbers for every token, so usually only the largest few are stored</dd>
                <dt>who writes</dt>
                <dd>A student that only read its teacher&apos;s texts has never seen its own mistakes. So let it write, and let the teacher judge every token</dd>
                <dt>simplified</dt>
                <dd>Both networks are tiny and really trained here. The animals are made up, and the teacher&apos;s scores are tripled to make it as sure as a large one</dd>
              </dl>
            </section>
          </div>
        </>
      )}
    </VisualizerPage>
  );
}

/* ── Three maps ──────────────────────────────────────────────────────── */

const MAP = 236;
const GAP = 28;
const CELLS = 48;
const px = (x: number) => ((x + 1) / 2) * MAP;
const py = (y: number) => ((1 - y) / 2) * MAP;

type Colour = readonly number[];
/** The theme's colours for cat, fox and dog, as numbers, to mix them. They follow a change of theme. */
function useColours(host: React.RefObject<HTMLElement | null>): readonly Colour[] | null {
  const [colours, setColours] = React.useState<readonly Colour[] | null>(null);
  React.useLayoutEffect(() => {
    const root = host.current?.closest("[data-theme]");
    if (!root) return;
    const read = () => {
      const style = getComputedStyle(root);
      setColours(["--data-1", "--anatomy-mid", "--data-2"].map((name) => [1, 3, 5].map((k) => parseInt(style.getPropertyValue(name).trim().slice(k, k + 2), 16))));
    };
    read();
    const watcher = new MutationObserver(read);
    watcher.observe(root, { attributes: true, attributeFilter: ["data-theme"] });
    return () => watcher.disconnect();
  }, [host]);
  return colours;
}

/** Chances as one small picture of mixed colours: each animal's colour has exactly its share. */
const Mix = React.memo(function Mix({ chances, colours }: { chances: (at: PlanePoint) => readonly number[]; colours: readonly Colour[] }) {
  const picture = React.useMemo(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = CELLS;
    const g = canvas.getContext("2d");
    if (!g) return "";
    const image = g.createImageData(CELLS, CELLS);
    for (let j = 0; j < CELLS; j++)
      for (let i = 0; i < CELLS; i++) {
        const p = chances([((i + 0.5) / CELLS) * 2 - 1, 1 - ((j + 0.5) / CELLS) * 2]);
        const at = (j * CELLS + i) * 4;
        for (let k = 0; k < 3; k++) image.data[at + k] = Math.round(p.reduce((sum, v, a) => sum + v * colours[a]![k]!, 0));
        image.data[at + 3] = 255;
      }
    g.putImageData(image, 0, 0);
    return canvas.toDataURL();
  }, [chances, colours]);
  return <image href={picture} width={MAP} height={MAP} preserveAspectRatio="none" />;
});

const sure = (p: readonly number[]) => {
  const top = p.indexOf(Math.max(...p));
  return p.map((_, i) => (i === top ? 1 : 0));
};

function MapFigure({ design, run, shot, pick, onPick }: { design: DistillDesign; run: DistillRun; shot: number; pick: PlanePoint; onPick: (at: PlanePoint) => void }) {
  const tip = useTooltip();
  const colours = useColours(tip.hostRef);
  const { from, teacher, temperature } = design;
  const taught = React.useCallback(
    (at: PlanePoint) => {
      const z = mlpLogits(teacherNet(teacher), at);
      return from === "choice" ? sure(z) : soften(z, from === "chances" ? temperature : 1);
    },
    [from, teacher, temperature],
  );
  const net = run.nets[shot]!;
  const now = React.useCallback((at: PlanePoint) => soften(mlpLogits(net, at)), [net]);
  const maps = [
    { title: "What is true", note: "nobody can see this", chances: trueChances },
    { title: "What the teacher says", note: from === "labels" ? "not asked" : from === "choice" ? "only its favourite" : `at temperature ${temperature}`, chances: taught },
    { title: "What the student thinks", note: `step ${(shot * STUDENT_STEPS) / SNAPSHOTS}`, chances: now },
  ];
  const place = (e: React.PointerEvent<SVGGElement> | React.MouseEvent<SVGGElement>): PlanePoint => {
    const box = e.currentTarget.querySelector(".di-frame")!.getBoundingClientRect();
    return [((e.clientX - box.x) / box.width) * 2 - 1, 1 - ((e.clientY - box.y) / box.height) * 2];
  };
  const near = (at: PlanePoint) => run.labelled.find((s) => Math.hypot(s.at[0] - at[0], s.at[1] - at[1]) < 0.05)?.at ?? at;
  const move = (e: React.KeyboardEvent) => {
    const by = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[e.key];
    if (!by) return;
    e.preventDefault();
    const limit = (v: number) => Math.max(-0.98, Math.min(0.98, v));
    onPick([limit(pick[0] + by[0]!), limit(pick[1] + by[1]!)]);
  };
  const spot = teacher === "biased" && from !== "labels";
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">
        The same animals, three times <span className="tag">trained in your browser</span>
      </h2>
      <ul className="viz-legend">
        {ANIMALS.map((a) => (
          <li key={a} data-animal={a}>
            {a}
          </li>
        ))}
        <li data-di="label">has a label</li>
        <li data-di="extra">only the teacher is asked</li>
        <li data-di="spot">blind spot</li>
      </ul>
      <svg viewBox={`0 0 ${3 * MAP + 2 * GAP} ${MAP + 74}`} role="group" aria-label="Maps of the animals">
        {maps.map(({ title, note, chances }, m) => (
          <g key={title} transform={`translate(${m * (MAP + GAP)} 0)`}>
            <text className="di-title" x={0} y={14}>
              {title}
            </text>
            <g
              className="di-map"
              transform="translate(0 24)"
              role="button"
              tabIndex={m === 0 ? 0 : -1}
              aria-label={`${title}. Click to choose an animal, or move with the arrow keys`}
              onKeyDown={move}
              onClick={(e) => onPick(near(place(e)))}
              onPointerMove={(e) => {
                const p = chances(place(e));
                tip.show(ANIMALS.map((a, i) => `${a} ${pct(p[i]!)}`).join(", "))(e);
              }}
              onPointerLeave={tip.hide}
            >
              <g className={m === 1 && from === "labels" ? "di-off" : undefined}>
                {colours ? <Mix chances={chances} colours={colours} /> : null}
              </g>
              {m === 2 ? <Dots run={run} /> : null}
              {m === 1 && spot ? <circle className="di-spot" cx={px(BLIND_SPOT.x)} cy={py(BLIND_SPOT.y)} r={(BLIND_SPOT.radius * MAP) / 2} /> : null}
              <circle className="di-pick-back" cx={px(pick[0])} cy={py(pick[1])} r={8} />
              <circle className="di-pick" cx={px(pick[0])} cy={py(pick[1])} r={8} />
              <rect className="di-frame" width={MAP} height={MAP} />
            </g>
            <text className="di-note" x={0} y={MAP + 44}>
              {note}
            </text>
          </g>
        ))}
        <text className="chart-tick" x={0} y={MAP + 66}>
          across: size, up: length of the fur
        </text>
      </svg>
      <p className="viz-axis-text">Mixed colours mean doubt. The ring is the animal shown below. Click to choose another one.</p>
      {tip.node}
    </div>
  );
}

const Dots = React.memo(function Dots({ run }: { run: DistillRun }) {
  return (
    <>
      <path className="di-extra" d={run.extra.map((at) => `M${px(at[0]).toFixed(1)} ${py(at[1]).toFixed(1)}h.01`).join("")} />
      {run.labelled.map((s, i) => (
        <circle key={i} className="di-point" data-animal={ANIMALS[s.label]} cx={px(s.at[0])} cy={py(s.at[1])} r={4.4} />
      ))}
    </>
  );
});

/* ── What the student is told about one animal ───────────────────────── */

function SeesFigure({ design, run, shot, pick }: { design: DistillDesign; run: DistillRun; shot: number; pick: PlanePoint }) {
  const z = mlpLogits(teacherNet(design.teacher), pick);
  const label = run.labelled.find((s) => s.at === pick)?.label;
  const labelUsed = design.from === "labels" || design.truth > 0;
  const T = design.temperature;
  const columns = [
    { name: "label", p: label === undefined ? null : ANIMALS.map((_, i) => (i === label ? 1 : 0)), used: labelUsed && label !== undefined },
    { name: "teacher", p: design.from === "choice" ? sure(z) : soften(z), used: design.from === "choice" || (design.from === "chances" && T === 1) },
    { name: `at T\u00a0=\u00a0${T}`, p: soften(z, T), used: design.from === "chances" },
    { name: "student now", p: soften(mlpLogits(run.nets[shot]!, pick)), used: true },
  ];
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">One animal, four opinions</h2>
      <table className="di-sees">
        <thead>
          <tr>
            <th scope="col">
              <span className="unseen">animal</span>
            </th>
            {columns.map((c, i) => (
              <th key={i} scope="col" data-used={c.used ? "" : undefined}>
                {c.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ANIMALS.map((a, k) => (
            <tr key={a} data-animal={a}>
              <th scope="row">{a}</th>
              {columns.map((c, i) => (
                <td key={i} data-used={c.used ? "" : undefined}>
                  <span className="di-bar">
                    <i style={{ width: c.p ? pct(c.p[k]!) : 0 }} />
                  </span>
                  {c.p ? pct(c.p[k]!) : "none"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="viz-axis-text">The student learns from the bright columns. The last one is what it thinks at temperature 1.</p>
    </div>
  );
}

/* ── Progress ────────────────────────────────────────────────────────── */

function ProgressChart({ design, run, stage }: { design: DistillDesign; run: DistillRun; stage: number }) {
  const [W, H] = [372, 220];
  const M = { left: 40, right: 12, top: 12, bottom: 38 };
  const x = (s: number) => M.left + (s / SNAPSHOTS) * (W - M.left - M.right);
  const y = (v: number) => H - M.bottom - v * (H - M.top - M.bottom);
  const at = (v: readonly number[]) => {
    const i = Math.floor(stage);
    return v[i]! + ((v[i + 1] ?? v[i]!) - v[i]!) * (stage - i);
  };
  const path = (v: readonly number[], until: number) => [...v.map((p, i) => [i, p] as const).filter(([i]) => i <= until), ...(until < SNAPSHOTS ? [[until, at(v)] as const] : [])].map(([i, p], k) => `${k ? "L" : "M"}${x(i).toFixed(1)} ${y(p).toFixed(1)}`).join("");
  const teacher = teacherRight(design.teacher);
  const level = design.from === "labels" ? BEST_SHARE : teacher;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">While it learns</h2>
      <ul className="viz-legend">
        <li data-di="right">right</li>
        <li data-di="agrees">agrees with the teacher</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`At the end ${pct(run.right.at(-1)!)} right, and ${pct(run.agrees.at(-1)!)} the same as the teacher`}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${M.left} ${y(v)}H${W - M.right}`} />
            <text className="chart-tick" x={M.left - 6} y={y(v) + 4} textAnchor="end">
              {pct(v)}
            </text>
          </g>
        ))}
        {[0, 100, 200, 300, 400].map((s) => (
          <text key={s} className="chart-tick" x={x((s / STUDENT_STEPS) * SNAPSHOTS)} y={H - M.bottom + 16} textAnchor={s === 400 ? "end" : "middle"}>
            {s}
          </text>
        ))}
        <text className="chart-tick" x={(M.left + W - M.right) / 2} y={H - 4} textAnchor="middle">
          training steps
        </text>
        <path className="di-level" d={`M${M.left} ${y(level)}H${W - M.right}`} />
        <text className="di-note" x={W - M.right} y={y(0.56)} textAnchor="end">
          dashed: {design.from === "labels" ? "the best possible" : "the teacher"}, {pct(level)}
        </text>
        {(["agrees", "right"] as const).map((kind) => (
          <g key={kind}>
            <path className="di-line" data-kind={kind} data-later="" d={path(run[kind], SNAPSHOTS)} />
            <path className="di-line" data-kind={kind} d={path(run[kind], stage)} />
            <circle className="di-now" data-kind={kind} cx={x(stage)} cy={y(at(run[kind]))} r={4.5} />
          </g>
        ))}
      </svg>
      <p className="viz-axis-text">The chance to be right, over 900 new animals. The kinds overlap, so nobody gets all.</p>
    </div>
  );
}

/* ── Twelve students with either teacher ─────────────────────────────── */

function StudentsChart({ students, seed, teacher }: { students: Readonly<Record<TeacherKind, readonly number[]>>; seed: number; teacher: TeacherKind | null }) {
  const tip = useTooltip();
  const [W, H] = [372, 226];
  const [LEFT, RIGHT, LOW, HIGH] = [14, 14, 0.55, 0.9];
  const x = (v: number) => LEFT + ((Math.max(LOW, Math.min(HIGH, v)) - LOW) / (HIGH - LOW)) * (W - LEFT - RIGHT);
  return (
    <div className="viz-figure" ref={tip.hostRef}>
      <h2 className="viz-figure-title">{STUDENTS} students with either teacher</h2>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={(Object.keys(TEACHERS) as TeacherKind[]).map((k) => `${TEACHERS[k]}: ${students[k].map((v) => pct(v)).join(", ")}`).join(". ")}>
        {[0.55, 0.65, 0.75, 0.85].map((v) => (
          <g key={v}>
            <path className="chart-grid" d={`M${x(v)} 18V${H - 42}`} />
            <text className="chart-tick" x={x(v)} y={H - 24} textAnchor={v === LOW ? "start" : "middle"}>
              {pct(v)}
            </text>
          </g>
        ))}
        <text className="chart-tick" x={W / 2} y={H - 4} textAnchor="middle">
          right on new animals
        </text>
        {(Object.keys(TEACHERS) as TeacherKind[]).map((kind, row) => {
          const y = 62 + row * 82;
          const scores = students[kind];
          const full = scores.length === STUDENTS;
          return (
            <g key={kind}>
              <text className="di-note" x={LEFT} y={y - 32}>
                {TEACHERS[kind].toLowerCase()}, {full ? `mean ${pct(mean(scores), 1)}` : `training ${scores.length + 1} of ${STUDENTS}`}
              </text>
              <path className="di-level" d={`M${x(teacherRight(kind))} ${y - 22}V${y + 22}`} />
              {full ? <path className="di-mean" d={`M${x(mean(scores))} ${y - 18}V${y + 18}`} /> : null}
              {scores.map((v, i) => (
                <circle key={i} className="di-student" data-on={i === seed && (teacher === kind || teacher === null) ? "" : undefined} cx={x(v)} cy={y + (((i * 5) % 12) - 5.5) * 2.4} r={4.6} onPointerMove={tip.show(`Student ${i + 1}: ${pct(v, 1)} right`)} onPointerLeave={tip.hide} />
              ))}
            </g>
          );
        })}
      </svg>
      <p className="viz-axis-text">One dot per student, the ringed one is on the maps. Solid line: their mean. Dashed: the teacher itself.</p>
      {tip.node}
    </div>
  );
}

/* ── Cover all, or pick one ──────────────────────────────────────────── */

function KindsFigure({ direction, onDirection }: { direction: KlDirection; onDirection: (d: KlDirection) => void }) {
  const [W, H] = [372, 160];
  const found = React.useMemo(() => ({ cover: bestHump("cover"), pick: bestHump("pick") }), []);
  const { between, missed } = found[direction];
  const q = useEased(found[direction].chances);
  const top = Math.max(...TWO_KINDS, ...found.pick.chances) * 1.06;
  const x = (i: number) => 6 + (i / (ANSWERS - 1)) * (W - 12);
  const y = (v: number) => H - 26 - (v / top) * (H - 36);
  const area = (p: readonly number[]) => `M${x(0)} ${y(0)}${p.map((v, i) => `L${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("")}L${x(ANSWERS - 1)} ${y(0)}Z`;
  return (
    <div className="viz-figure">
      <h2 className="viz-figure-title">
        Room for one hump only <span className="tag">calculated</span>
      </h2>
      <div className="seg di-pick-seg" role="group" aria-label="What it is punished for">
        {(["cover", "pick"] as const).map((d) => (
          <button key={d} type="button" aria-pressed={d === direction} onClick={() => onDirection(d)}>
            {d === "cover" ? "Cover all" : "Pick one"}
          </button>
        ))}
      </div>
      <ul className="viz-legend">
        <li data-di="teacher">teacher&apos;s answers</li>
        <li data-di="student">student&apos;s answers</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${pct(between)} of the student's answers are ones that the teacher hardly gives; ${pct(missed)} of the teacher's answers are missing`}>
        <path className="di-kinds" d={area(TWO_KINDS)} />
        <path className="di-hump" d={area(q)} />
        <text className="di-note" x={x(12)} y={H - 6} textAnchor="middle">
          walk
        </text>
        <text className="di-note" x={x(28)} y={H - 6} textAnchor="middle">
          take the bus
        </text>
      </svg>
      <p className="viz-axis-text">
        Answers to “How do I get there?” {direction === "cover" ? "KL(teacher ‖ student)" : "KL(student ‖ teacher)"}: {pct(between)} of the student&apos;s are ones the teacher hardly gives, {pct(missed)} of the teacher&apos;s are never given.
      </p>
    </div>
  );
}
