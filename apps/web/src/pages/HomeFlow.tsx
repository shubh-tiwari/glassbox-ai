import { useCurrentInView } from "../components/useCurrentInView";
import type * as React from "react";
import { TOPICS, type Topic, type TopicId } from "../catalog";

/* One small drawing per topic, each in a 150 × 90 box. They hint at the visualizers inside. */

const Architecture = (
  <>
    {[8, 22, 36].map((y) => (
      <rect key={y} className="flow-part" x={30} y={y} width={90} height={10} rx={2} />
    ))}
    {[15, 45, 75, 105].map((x, i) => (
      <path key={x} className="flow-line" style={{ opacity: 0.35 + i * 0.2 }} d={`M135 76 Q ${(135 + x) / 2} ${76 - (135 - x) * 0.34} ${x} 76`} />
    ))}
    {[15, 45, 75, 105].map((x) => (
      <circle key={x} className="flow-dot" cx={x} cy={80} r={3.5} />
    ))}
    <circle className="flow-lit" cx={135} cy={80} r={3.5} />
  </>
);

const TRAINING_CURVE = "M24 14 C 40 60, 70 66, 136 68";
const Training = (
  <>
    <path className="flow-axis" d="M20 8 V78 H140" />
    <path className="flow-line" data-dashed="" d="M24 72 H136" />
    <path className="flow-line" data-strong="" d={TRAINING_CURVE} />
    <circle className="flow-lit flow-descend" r={3.5} style={{ offsetPath: `path("${TRAINING_CURVE}")` } as React.CSSProperties} />
  </>
);

const FineTuning = (
  <>
    <rect className="flow-part" x={14} y={14} width={62} height={62} rx={2} />
    <text className="flow-glyph-text" x={45} y={49} textAnchor="middle">
      W
    </text>
    <path className="flow-line" data-strong="" d="M84 45 H96 M90 39 V51" />
    <rect className="flow-lit-part" x={104} y={14} width={9} height={62} rx={1.5} />
    <rect className="flow-lit-part" x={117} y={14} width={26} height={9} rx={1.5} />
    <text className="flow-glyph-text" x={130} y={49} textAnchor="middle">
      B·A
    </text>
  </>
);

const Inference = (
  <>
    {[0, 1, 2, 3, 4, 5].map((i) => (
      <rect key={i} className="flow-token" x={10 + i * 18} y={12} width={14} height={14} rx={2} />
    ))}
    <rect className="flow-lit-part flow-blink" x={118} y={12} width={14} height={14} rx={2} />
    <rect className="flow-part" x={10} y={44} width={130} height={36} rx={2} />
    {Array.from({ length: 19 }, (_, j) => (
      <path key={j} className="flow-line" d={`M${17 + j * 4} 50 V74`} />
    ))}
    <path className="flow-line flow-blink" data-lit="" d="M93 50 V74" />
  </>
);

const Agents = (
  <>
    <circle className="flow-part" cx={38} cy={36} r={19} />
    <text className="flow-glyph-text" x={38} y={39.5} textAnchor="middle">
      LLM
    </text>
    <rect className="flow-part" x={96} y={19} width={38} height={34} rx={2} />
    <text className="flow-glyph-text" x={115} y={39.5} textAnchor="middle">
      tool
    </text>
    <path className="flow-line flow-march" data-strong="" d="M54 24 Q 75 8 95 24" markerEnd="url(#flow-arrow)" />
    <path className="flow-line flow-march" data-strong="" d="M95 50 Q 75 66 55 50" markerEnd="url(#flow-arrow)" />
    <rect className="flow-part" x={14} y={72} width={122} height={8} rx={2} />
    <rect className="flow-token" x={14} y={72} width={74} height={8} rx={2} />
  </>
);

const SystemDesign = (
  <>
    {[25, 45, 65].map((y) => (
      <path key={y} className="flow-line" d={`M15 ${y} L36 45`} />
    ))}
    {[25, 45, 65].map((y) => (
      <circle key={y} className="flow-dot" cx={12} cy={y} r={3.5} />
    ))}
    <path className="flow-line" d="M54 45 L78 27 M54 45 L78 63 M108 27 L122 42 M108 63 L122 50" />
    <rect className="flow-lit-part" x={36} y={36} width={18} height={18} rx={2} />
    <rect className="flow-part" x={78} y={16} width={30} height={22} rx={2} />
    <rect className="flow-part" x={78} y={52} width={30} height={22} rx={2} />
    <path className="flow-part" d="M122 38 V54 A11 4 0 0 0 144 54 V38" />
    <ellipse className="flow-part" cx={133} cy={38} rx={11} ry={4} />
  </>
);

const GLYPH: Record<TopicId, React.ReactNode> = { architecture: Architecture, training: Training, finetuning: FineTuning, inference: Inference, agents: Agents, "system-design": SystemDesign };

const STATION = 180;
const GAP = 36;
const TOP = 44;
const HEIGHT = 152;
/** Length of the line that joins the chosen topic to its pages below. */
const STEM = 22;
const WIDTH = TOPICS.length * STATION + (TOPICS.length - 1) * GAP;

/** The whole site as one path: the life of a model. `hrefOf` says where a stop leads. */
export function HomeFlow({ selected, hrefOf = (topic) => `#/topic/${topic.id}` }: { selected: TopicId | null; hrefOf?: (topic: Topic) => string }) {
  const row = useCurrentInView<HTMLElement>(selected);
  return (
    <nav ref={row} className="flow" aria-label="Topics, from designing a model to running it at scale">
      <svg viewBox={`0 0 ${WIDTH} ${TOP + HEIGHT + STEM}`}>
        <defs>
          <marker id="flow-arrow" viewBox="0 0 8 8" refX={7} refY={4} markerWidth={7} markerHeight={7} orient="auto-start-reverse">
            <path className="flow-head" d="M0 0 L8 4 L0 8 Z" />
          </marker>
        </defs>
        {TOPICS.map((topic, i) => {
          const on = topic.id === selected;
          return (
            <g key={topic.id} transform={`translate(${i * (STATION + GAP)} 0)`}>
              {i > 0 ? <path className="flow-line flow-march" data-strong="" d={`M${-GAP + 5} ${TOP + 60} H-6`} markerEnd="url(#flow-arrow)" /> : null}
              <a className="flow-station" href={hrefOf(topic)} aria-current={on ? "true" : undefined} aria-label={`${topic.name}: ${topic.about}`}>
                <text className="flow-step" x={0} y={28}>
                  {String(i + 1).padStart(2, "0")} · {topic.verb.toUpperCase()}
                </text>
                <rect x={1} y={TOP} width={STATION - 2} height={HEIGHT} rx={3} />
                <g className="flow-glyph" transform={`translate(15 ${TOP + 14})`}>
                  {GLYPH[topic.id]}
                </g>
                <text className="flow-name" x={STATION / 2} y={TOP + 134} textAnchor="middle">
                  {topic.name}
                </text>
              </a>
              {on ? <path className="flow-stem" d={`M${STATION / 2} ${TOP + HEIGHT} V${TOP + HEIGHT + STEM}`} /> : null}
            </g>
          );
        })}
      </svg>
    </nav>
  );
}
