import * as React from "react";

/** `code`, **bold** and [links](https://…) inside a line. */
function inline(text: string): React.ReactNode[] {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\(https:[^)\s]+\))/g).map((part, i) => {
    if (part.startsWith("`")) return <code key={i}>{part.slice(1, -1)}</code>;
    if (part.startsWith("**")) return <b key={i}>{part.slice(2, -2)}</b>;
    const link = /^\[(.+)\]\((https:.+)\)$/.exec(part);
    if (link)
      return (
        <a key={i} href={link[2]} target="_blank" rel="noreferrer">
          {link[1]}
        </a>
      );
    return part;
  });
}

/**
 * Renders the small subset of Markdown the exercise READMEs use:
 * headings, paragraphs, bullet and numbered lists, and fenced code.
 */
export function Markdown({ text }: { text: string }) {
  const out: React.ReactNode[] = [];
  const lines = text.split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i]!;
    if (line.startsWith("```")) {
      const body: string[] = [];
      for (i++; i < lines.length && !lines[i]!.startsWith("```"); i++) body.push(lines[i]!);
      i++;
      out.push(
        <pre key={out.length}>
          <code>{body.join("\n")}</code>
        </pre>,
      );
    } else if (/^#{1,3} /.test(line)) {
      const level = line.indexOf(" ");
      const Tag = level === 1 ? "h2" : "h3";
      out.push(<Tag key={out.length}>{inline(line.slice(level + 1))}</Tag>);
      i++;
    } else if (/^(- |\d+\. )/.test(line)) {
      const ordered = /^\d/.test(line);
      const items: string[] = [];
      for (; i < lines.length && /^(- |\d+\. )/.test(lines[i]!); i++) items.push(lines[i]!.replace(/^(- |\d+\. )/, ""));
      const List = ordered ? "ol" : "ul";
      out.push(
        <List key={out.length}>
          {items.map((item, n) => (
            <li key={n}>{inline(item)}</li>
          ))}
        </List>,
      );
    } else if (line.trim() === "") {
      i++;
    } else {
      const body: string[] = [];
      for (; i < lines.length && lines[i]!.trim() !== "" && !/^(```|#{1,3} |- |\d+\. )/.test(lines[i]!); i++) body.push(lines[i]!);
      out.push(<p key={out.length}>{inline(body.join(" "))}</p>);
    }
  }
  return <div className="md">{out}</div>;
}
