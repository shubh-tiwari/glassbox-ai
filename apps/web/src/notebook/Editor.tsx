import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { python } from "@codemirror/lang-python";
import { bracketMatching, HighlightStyle, indentOnInput, indentUnit, syntaxHighlighting } from "@codemirror/language";
import { EditorState } from "@codemirror/state";
import { EditorView, drawSelection, highlightActiveLine, keymap, lineNumbers } from "@codemirror/view";
import { tags as t } from "@lezer/highlight";
import * as React from "react";

/** Colours come from the page, so the editor follows its theme. */
const colours = HighlightStyle.define([
  { tag: [t.keyword, t.operatorKeyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword], color: "var(--nb-keyword)" },
  { tag: [t.string, t.special(t.string)], color: "var(--nb-string)" },
  { tag: [t.number, t.bool, t.null], color: "var(--nb-number)" },
  { tag: [t.comment, t.lineComment], color: "var(--anatomy-muted)" },
  { tag: [t.function(t.definition(t.variableName)), t.definition(t.className)], color: "var(--anatomy-strong)", fontWeight: "600" },
]);

const theme = EditorView.theme({
  "&": { color: "var(--anatomy-strong)", fontSize: "12.5px", backgroundColor: "transparent" },
  "&.cm-focused": { outline: "none" },
  ".cm-scroller": { fontFamily: "var(--anatomy-mono)", lineHeight: "1.6" },
  ".cm-content": { padding: "10px 0", caretColor: "var(--anatomy-strong)" },
  ".cm-gutters": { backgroundColor: "transparent", color: "var(--anatomy-muted)", border: "none", paddingLeft: "6px" },
  ".cm-activeLine": { backgroundColor: "transparent" },
  "&.cm-focused .cm-activeLine": { backgroundColor: "color-mix(in srgb, var(--anatomy-mid) 12%, transparent)" },
  ".cm-cursor": { borderLeftColor: "var(--anatomy-strong)" },
  "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground": { background: "color-mix(in srgb, var(--data-1) 35%, transparent)" },
  "&.cm-focused .cm-matchingBracket": { backgroundColor: "color-mix(in srgb, var(--data-1) 30%, transparent)" },
});

interface Props {
  code: string;
  label: string;
  readOnly?: boolean;
  onChange?: (code: string) => void;
  /** `advance` is true for Shift+Enter, which goes on to the next cell. */
  onRun?: (advance: boolean) => void;
  onFocus?: () => void;
}

export function Editor({ code, label, readOnly = false, onChange, onRun, onFocus }: Props) {
  const host = React.useRef<HTMLDivElement>(null);
  const view = React.useRef<EditorView | null>(null);
  const latest = React.useRef({ onChange, onRun });
  React.useLayoutEffect(() => {
    latest.current = { onChange, onRun };
  });

  React.useLayoutEffect(() => {
    const run = (advance: boolean) => () => {
      latest.current.onRun?.(advance);
      return true;
    };
    const editor = new EditorView({
      parent: host.current!,
      state: EditorState.create({
        doc: code,
        extensions: [
          readOnly ? [EditorState.readOnly.of(true)] : [keymap.of([{ key: "Shift-Enter", run: run(true) }, { key: "Mod-Enter", run: run(false) }, ...defaultKeymap, ...historyKeymap, indentWithTab]), history(), highlightActiveLine()],
          lineNumbers(),
          drawSelection(),
          indentOnInput(),
          bracketMatching(),
          indentUnit.of("    "),
          EditorState.tabSize.of(4),
          python(),
          syntaxHighlighting(colours),
          theme,
          EditorView.contentAttributes.of({ "aria-label": label }),
          EditorView.updateListener.of((update) => {
            if (update.docChanged) latest.current.onChange?.(update.state.doc.toString());
          }),
        ],
      }),
    });
    view.current = editor;
    return () => editor.destroy();
    // The editor keeps its own text; changes from outside are applied below.
  }, [label, readOnly]);

  React.useLayoutEffect(() => {
    const editor = view.current;
    if (editor && editor.state.doc.toString() !== code) editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: code } });
  }, [code]);

  return <div ref={host} onFocus={onFocus} className="nb-editor" />;
}
