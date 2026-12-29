/** Runs Python away from the page, so that a long calculation never freezes it. */
import runtime from "./runtime.py?raw";
import type { FromWorker, ToWorker } from "./messages";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
/** An endless print must not fill the memory of the page. */
const MOST_TEXT = 60_000;

interface Pyodide {
  lockfile: { packages: Record<string, { file_name: string; depends: string[] }> };
  runPython(code: string): unknown;
  loadPackage(names: string[], options: { messageCallback: (text: string) => void }): Promise<unknown>;
  loadPackagesFromImports(code: string, options: { messageCallback: (text: string) => void }): Promise<unknown>;
  setInterruptBuffer(buffer: Uint8Array): void;
  globals: { get(name: string): (...args: unknown[]) => string };
}

const post = (message: FromWorker) => self.postMessage(message);

let python: Pyodide;
let sent = 0;
let waiting = "";
let last = 0;

function flush() {
  if (waiting) post({ type: "text", text: waiting });
  waiting = "";
  last = performance.now();
}

function print(text: string) {
  if (sent > MOST_TEXT) return;
  sent += text.length;
  waiting += sent > MOST_TEXT ? `${text.slice(0, 200)}\n… the rest is not shown.\n` : text;
  // Python keeps this thread busy, so there is no timer to rely on: send at most every 50 ms, and at the end.
  if (performance.now() - last > 50) flush();
}

const quiet = { messageCallback: () => {} };

/** What Python needs to start, with its size once unpacked. */
const PARTS: Readonly<Record<string, number>> = {
  "pyodide.asm.wasm": 9_597_892,
  "python_stdlib.zip": 2_545_550,
  "pyodide.asm.mjs": 1_250_259,
  "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl": 2_930_000,
};

/** Fetches those files side by side and says how far it is. Pyodide then finds them in the browser's cache. */
async function fetchParts() {
  const all = Object.values(PARTS).reduce((a, b) => a + b, 0);
  let got = 0;
  let shown = -1;
  await Promise.all(
    Object.keys(PARTS).map(async (name) => {
      const reader = (await fetch(PYODIDE + name)).body!.getReader();
      for (let part = await reader.read(); !part.done; part = await reader.read()) {
        got += part.value.length;
        const percent = Math.min(99, Math.floor((100 * got) / all));
        if (percent > shown) post({ type: "loading", what: `Python, ${percent}%` });
        shown = Math.max(shown, percent);
      }
    }),
  );
}

async function start(files: Record<string, string>, interrupt: Uint8Array | null) {
  // If this fails, loading below fails too, and says why.
  await fetchParts().catch(() => {});
  const { loadPyodide } = (await import(/* @vite-ignore */ `${PYODIDE}pyodide.mjs`)) as { loadPyodide: (options: { indexURL: string; packages: string[] }) => Promise<Pyodide> };
  python = await loadPyodide({ indexURL: PYODIDE, packages: ["numpy"] });
  if (interrupt) python.setInterruptBuffer(interrupt);
  python.runPython(runtime);
  python.globals.get("setup")(JSON.stringify(files), print, (svg: string) => {
    flush();
    post({ type: "figure", svg });
  });
}

/** Fetches packages into the browser's cache, one after another, so they are there by the time a cell needs them. */
async function fetchAhead(names: string[]) {
  const { packages } = python.lockfile;
  const seen = new Set<string>(["numpy"]);
  const visit = (name: string) => {
    if (seen.has(name) || !packages[name]) return;
    seen.add(name);
    packages[name].depends.forEach(visit);
  };
  names.forEach(visit);
  seen.delete("numpy");
  for (const name of seen) await fetch(PYODIDE + packages[name]!.file_name).then((r) => r.arrayBuffer());
}

let testing = false;
let drawing = false;

async function answer(message: ToWorker) {
  if (message.type === "start") {
    await start(message.files, message.interrupt);
    post({ type: "ready" });
    void fetchAhead(["pytest", "matplotlib"]).catch(() => {});
  } else if (message.type === "run") {
    sent = 0;
    if (/\bmatplotlib\b/.test(message.code) && !drawing) {
      post({ type: "loading", what: "Matplotlib, about 10 MB" });
      await python.loadPackage(["matplotlib"], quiet);
      python.globals.get("finish_backend")();
      drawing = true;
    }
    // Other packages Pyodide knows, such as SciPy, are fetched when a cell imports them.
    await python.loadPackagesFromImports(message.code, quiet).catch(() => {});
    post({ type: "started" });
    const from = performance.now();
    const result = JSON.parse(python.globals.get("run")(message.code, message.label));
    flush();
    post({ type: "ran", ms: performance.now() - from, ...result });
  } else {
    if (!testing) {
      post({ type: "loading", what: "the tests" });
      await python.loadPackage(["pytest"], quiet);
      testing = true;
    }
    post({ type: "started" });
    post({ type: "checked", ...JSON.parse(python.globals.get("check")(JSON.stringify(message.names))) });
  }
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  answer(event.data).catch((error: unknown) => post({ type: "broken", message: error instanceof Error ? error.message : String(error) }));
};
