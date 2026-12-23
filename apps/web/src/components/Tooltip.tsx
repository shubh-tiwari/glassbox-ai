import * as React from "react";

/**
 * A tooltip that follows the pointer inside one figure.
 * Put `host` props on a positioned wrapper, call `show(text)` from pointer handlers, and render `node` inside the wrapper.
 */
export function useTooltip() {
  const hostRef = React.useRef<HTMLDivElement>(null);
  const [tip, setTip] = React.useState<{ x: number; y: number; text: string } | null>(null);
  const show = (text: string) => (event: React.PointerEvent | React.FocusEvent) => {
    const host = hostRef.current?.getBoundingClientRect();
    if (!host) return;
    const target = (event.currentTarget as Element).getBoundingClientRect();
    const x = "clientX" in event && event.clientX ? event.clientX - host.left : target.left + target.width / 2 - host.left;
    const y = "clientY" in event && event.clientY ? event.clientY - host.top : target.top - host.top;
    setTip({ x: Math.min(Math.max(x, 90), Math.max(90, host.width - 90)), y, text });
  };
  const hide = () => setTip(null);
  const node = tip ? (
    <div className="tip" role="status" style={{ left: tip.x, top: tip.y }}>
      {tip.text}
    </div>
  ) : null;
  return { hostRef, show, hide, node };
}
