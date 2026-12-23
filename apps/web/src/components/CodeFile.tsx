import * as React from "react";

/** A source file shown in full, with its path and a copy button. */
export function CodeFile({ path, text, note }: { path: string; text: string; note?: string }) {
  const [copied, setCopied] = React.useState<"yes" | "failed" | null>(null);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied("yes");
    } catch {
      setCopied("failed");
    }
    window.setTimeout(() => setCopied(null), 1600);
  };
  const lines = text.replace(/\n$/, "").split("\n").length;
  return (
    <figure className="code-file">
      <figcaption>
        <span className="code-path">{path}</span>
        <span className="code-note">{note ?? `${lines} lines`}</span>
        <button type="button" onClick={copy}>
          {copied === "yes" ? "Copied" : copied === "failed" ? "Copy failed" : "Copy"}
        </button>
      </figcaption>
      <pre tabIndex={0}>
        <code>{text.replace(/\n$/, "")}</code>
      </pre>
    </figure>
  );
}
