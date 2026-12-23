// Draws the home page's flow, with every page listed, as docs/flow-{dark,light}.svg for the README.
// Run after changing the catalog or the flow: pnpm readme-flow
import { readFileSync, writeFileSync } from "node:fs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const web = new URL("../", import.meta.url);
const read = (path) => readFileSync(new URL(path, web), "utf8");
const block = (css, start) => css.slice(css.indexOf("{", css.indexOf(start)) + 1, css.indexOf("}", css.indexOf(start)));

const server = await createServer({ root: web.pathname, server: { middlewareMode: true }, appType: "custom", logLevel: "error" });
const { TOPICS } = await server.ssrLoadModule("/src/catalog.ts");
const { HomeFlow } = await server.ssrLoadModule("/src/pages/HomeFlow.tsx");
const html = renderToStaticMarkup(createElement(HomeFlow, { selected: null }));
await server.close();

const kit = read("src/machines/kit/iso.css");
const viz = read("src/pages/viz.css");
const rules = read("src/app/styles.css").split("\n").filter((line) => /^(\.flow-|@keyframes flow-)/.test(line)).join("\n");
const [, , width, height] = html.match(/viewBox="([^"]+)"/)[1].split(" ").map(Number);
// An image cannot hold links, so they become plain groups.
const flow = html.slice(html.indexOf("<svg"), html.indexOf("</svg>")).replace(/^<svg[^>]*>/, "").replace(/<a /g, "<g ").replace(/<\/a>/g, "</g>").replace(/ href="#[^"]*"/g, "");

const LINE = 21;
const pitch = (width + 36) / TOPICS.length;
const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const pages = TOPICS.map((topic, i) => topic.items.map((item, j) => `<text class="page" x="${i * pitch + 2}" y="${height + 6 + j * LINE}">${escape(item.name)}</text>`).join("")).join("\n");
const H = height + Math.max(...TOPICS.map((t) => t.items.length)) * LINE;
const PAD = 24;

for (const theme of ["dark", "light"]) {
  const colours = block(kit, ".iso") + (theme === "light" ? block(kit, '.iso[data-theme="light"]') : "") + block(viz, theme === "light" ? '.iso[data-theme="light"]' : ".iso {");
  writeFileSync(
    new URL(`../../docs/flow-${theme}.svg`, web),
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${-PAD} ${-PAD / 2} ${width + 2 * PAD} ${H + PAD}" role="img" aria-label="${escape(TOPICS.map((t) => t.name).join(", then "))}">
<style>
svg { ${colours} --rule: color-mix(in srgb, var(--anatomy-mid) 45%, transparent); }
${rules}
.flow-station .flow-step { fill: var(--anatomy-text); }
.flow-station .flow-name { fill: var(--anatomy-strong); }
.flow-glyph { opacity: 1; }
.page { font: 13.5px ui-sans-serif, system-ui, sans-serif; fill: var(--anatomy-text); }
@media (prefers-reduced-motion: reduce) { .flow-march, .flow-blink { animation: none; } .flow-descend { animation: none; offset-distance: 100%; } }
</style>
<rect x="${-PAD}" y="${-PAD / 2}" width="${width + 2 * PAD}" height="${H + PAD}" rx="6" fill="var(--anatomy-page)"/>
${flow}
${pages}
</svg>
`,
  );
}
