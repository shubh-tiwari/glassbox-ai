import * as React from "react";

const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export interface Player {
  /** Where the clock stands, from 0 to 1. At 1 the picture is finished. */
  readonly t: number;
  readonly playing: boolean;
  /** Run from `from` (default: here, or the start if finished) to `to`. */
  readonly play: (from?: number, to?: number) => void;
  /** Like play, but jumps straight to `to` for readers who asked for less motion. */
  readonly show: (from: number, to: number) => void;
  readonly pause: () => void;
  readonly seek: (t: number) => void;
  /** Stop and show the finished picture. */
  readonly finish: () => void;
  /** Attach to the bar: the clock only runs while its figure is on screen. */
  readonly ref: React.RefCallback<HTMLElement>;
}

/** One clock per page. It opens playing, runs once, and rests at the finished picture. See docs/MOTION.md. */
export function usePlayer(seconds: number): Player {
  const [t, setT] = React.useState(() => (reducedMotion() ? 1 : 0));
  /** Where the clock is heading; null while paused. */
  const [goal, setGoal] = React.useState<number | null>(() => (reducedMotion() ? null : 1));
  const [host, ref] = React.useState<HTMLElement | null>(null);
  const [onScreen, setOnScreen] = React.useState(false);
  const now = React.useRef(t);
  const length = React.useRef(seconds);
  length.current = seconds;

  React.useEffect(() => {
    const figure = host?.parentElement;
    if (!figure) {
      setOnScreen(false);
      return;
    }
    const observer = new IntersectionObserver((entries) => setOnScreen(entries.at(-1)!.isIntersecting), { rootMargin: "-80px 0px 0px" }); // the header covers the top
    observer.observe(figure);
    return () => observer.disconnect();
  }, [host]);

  React.useEffect(() => {
    if (goal === null || !onScreen) return;
    let last = performance.now();
    let frame = window.requestAnimationFrame(function tick(at) {
      // A tab that was in the background must not jump ahead.
      now.current = Math.min(goal, now.current + Math.min(100, Math.max(0, at - last)) / 1000 / length.current);
      last = at;
      setT(now.current);
      if (now.current >= goal) setGoal(null);
      else frame = window.requestAnimationFrame(tick);
    });
    return () => window.cancelAnimationFrame(frame);
  }, [goal, onScreen]);

  return React.useMemo(() => {
    const seek = (to: number) => {
      now.current = Math.min(1, Math.max(0, to));
      setT(now.current);
      setGoal(null);
    };
    const play = (from = now.current >= 1 ? 0 : now.current, to = 1) => {
      seek(from);
      setGoal(to);
    };
    return { t, playing: goal !== null, play, show: (from: number, to: number) => (reducedMotion() ? seek(to) : play(from, to)), pause: () => setGoal(null), seek, finish: () => seek(1), ref };
  }, [t, goal]);
}

/** Play, pause, replay and scrub. `children` says what the reader is looking at right now. */
export function PlayerBar({ player, label, children }: { player: Player; label: string; children: React.ReactNode }) {
  const { t, playing } = player;
  return (
    <div className="player" ref={player.ref} role="group" aria-label={label}>
      <button type="button" className="try" onClick={() => (playing ? player.pause() : player.play())}>
        {playing ? "Pause" : t >= 1 ? "Replay" : "Play"}
      </button>
      <input type="range" min={0} max={1000} value={Math.round(t * 1000)} aria-label={`${label}: position`} aria-valuetext={`${Math.round(t * 100)}%`} onChange={(e) => player.seek(Number(e.target.value) / 1000)} />
      <p>{children}</p>
    </div>
  );
}
