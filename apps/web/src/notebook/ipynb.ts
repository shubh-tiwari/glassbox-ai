import type { Cell, CodeCell } from "./cells";
import type { NotebookFiles } from "./session";

/** The last cell of a downloaded notebook: the same tests as on the site, without any other file. */
function checkCell({ folder, testFile, tests, expected }: NotebookFiles): string {
  const files = { [testFile]: tests, ...(expected ? { "expected.json": expected } : {}) };
  return `# Checks everything above with the exercise's tests (needs: pip install numpy pytest matplotlib).
import json, os, pathlib, sys, tempfile
import pytest

files = json.loads(${pythonString(JSON.stringify(files))})
folder = pathlib.Path(tempfile.mkdtemp(prefix="${folder}-"))
for name, text in files.items():
    (folder / name).write_text(text, encoding="utf-8")

sys.modules["starter"] = sys.modules["__main__"]  # the tests import this notebook
sys.modules.pop("${testFile.replace(/\.py$/, "")}", None)
os.environ["PRACTICE_IMPL"] = "starter"
pytest.main(["-q", "-p", "no:cacheprovider", str(folder)]);`;
}

/** A JSON string is a valid Python string too, apart from characters outside the basic plane, which are kept as they are. */
const pythonString = (text: string) => JSON.stringify(text);

export function toIpynb(cells: readonly Cell[], codeOf: (cell: CodeCell) => string, files: NotebookFiles): string {
  const source = (text: string) => text.split("\n").map((line, i, all) => (i < all.length - 1 ? `${line}\n` : line));
  const code = (id: string, text: string) => ({ cell_type: "code", id, metadata: {}, execution_count: null, outputs: [], source: source(text) });
  return JSON.stringify(
    {
      nbformat: 4,
      nbformat_minor: 5,
      metadata: { kernelspec: { display_name: "Python 3", language: "python", name: "python3" }, language_info: { name: "python" } },
      cells: [...cells.map((c) => (c.kind === "text" ? { cell_type: "markdown", id: c.id, metadata: {}, source: source(c.text) } : code(c.id, codeOf(c)))), code("checks", checkCell(files))],
    },
    null,
    1,
  );
}

export function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "application/x-ipynb+json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
