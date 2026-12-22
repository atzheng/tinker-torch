import { useRef, useState } from 'react';
import {
  embedCsv,
  hasTable,
  isRealSet,
  loadRealSet,
  paramsFromJson,
  paramsToJson,
  parseFileText,
  registerEmbeddedCsv,
  serializeFile,
  type LossMode,
  type Preset,
  type SaveFile,
} from '@tinker/core';
import { parseRoute } from '../routes/lectureRoute.js';
import type { ActivePreset } from '../state/presetSlice.js';
import { useStore } from '../state/store.js';
import { useUiShown } from '../state/disclosure.js';
import { recordLoad } from '../state/weightHistory.js';
import { encodeShare, SHARE_TOO_LARGE } from '../share/shareLink.js';
import { Popover } from './Popover.js';
import styles from './FileMenu.module.css';

/** Label of an opened CSV whose file has no name. */
export const DEFAULT_CSV_NAME = 'your data';

export const SAVE_FILE_NAME = 'tinker-model.tinker.json';

/** Text of the file Save would write; weights only when asked for and available. */
export function saveText(withWeights: boolean): string {
  const { graph, host, preset, csvName } = useStore.getState();
  // The rows of an opened CSV travel with the file, so a student's session needs no CSV of its own.
  const csv = graph.data.set === 'csv' ? embedCsv(csvName ?? DEFAULT_CSV_NAME) : null;
  const text = serializeFile(graph, withWeights && host ? paramsToJson(host) : undefined, csv);
  if (!preset) return text;
  // A preset that is being edited stays a preset: title, prompt, locked ids and the disclosure lists are written back.
  const doc = JSON.parse(text) as Record<string, unknown>;
  doc['title'] = preset.title;
  if (preset.prompt !== undefined) doc['prompt'] = preset.prompt;
  if (preset.instructions !== undefined) doc['instructions'] = preset.instructions;
  if (preset.labels) doc['labels'] = preset.labels;
  if (preset.options) doc['options'] = preset.options;
  if (preset.names) doc['names'] = preset.names;
  if (preset.macros) doc['macros'] = preset.macros;
  if (preset.checks !== undefined) doc['checks'] = preset.checks;
  if (preset.locked.length > 0) doc['locked'] = preset.locked;
  const { show } = useStore.getState();
  if (show) doc['show'] = show;
  return JSON.stringify(doc, null, 2) + '\n';
}

/**
 * Loads the text of a file into the store. Returns the notice to show: an error sentence (the
 * current graph is left alone) or, when saved weights did not fit, a plain sentence about it.
 */
export function loadText(text: string): { ok: boolean; message: string | null } {
  const parsed = parseFileText(text);
  if (!parsed.ok) return { ok: false, message: parsed.error };
  return loadParsed(parsed.file);
}

/**
 * Loads a parsed file (also a bundled preset). A preset's title, prompt and locked ids are kept in
 * the store (locked ids the graph does not have are ignored); a plain file clears any preset.
 */
export function loadParsed(file: SaveFile | Preset): { ok: boolean; message: string | null } {
  const set = file.graph.data.set;
  // The file carries its rows: they replace any CSV open in this session (as opening one does).
  // `prevCsv` lets a rejected load put the session's CSV back.
  const prevCsv = file.csv && set === 'csv' ? embedCsv(useStore.getState().csvName) : null;
  const prevGraph = useStore.getState().graph;
  if (file.csv && set === 'csv') {
    registerEmbeddedCsv(file.csv);
    useStore.setState({ csvName: file.csv.name || DEFAULT_CSV_NAME });
  }
  if (isRealSet(set) && !hasTable(set)) {
    if (set === 'csv') {
      return {
        ok: false,
        message: 'This file uses a CSV that is not open. Open the CSV from the Data menu first.',
      };
    }
    // A bundled dataset: load its rows (from the app's own files), then load the file.
    loadRealSet(set).then(
      () => {
        // A lesson opened meanwhile keeps the store (a stage route reloads when it is back).
        if (parseRoute(globalThis.location?.hash ?? '').kind !== 'lesson') loadParsed(file);
      },
      () =>
        useStore.setState({
          error: 'The dataset could not be loaded. Reload the page and try again.',
        }),
    );
    return { ok: true, message: null };
  }
  const s = useStore.getState();
  let active: ActivePreset | null = null;
  if ('title' in file) {
    const ids = new Set(file.graph.nodes.map((n) => n.id));
    active = {
      title: file.title,
      locked: (file.locked ?? []).filter((id) => ids.has(id)),
    };
    if (file.prompt !== undefined) active.prompt = file.prompt;
    if (file.instructions !== undefined) active.instructions = file.instructions;
    if (file.labels !== undefined) active.labels = file.labels;
    if (file.names !== undefined) active.names = file.names;
    if (file.macros !== undefined) active.macros = file.macros;
    if (file.options !== undefined) active.options = file.options;
    if (file.checks !== undefined) active.checks = file.checks;
  }
  // A load is a new run from the file's seed, one undo step. The graph is a new object each time,
  // so loading the same file object again is a new run too.
  const graph = { ...file.graph };
  recordLoad(s.graph, graph);
  s.apply({ ok: true, graph }, active, 'show' in file ? (file.show ?? null) : null);
  if (prevCsv && useStore.getState().graph === prevGraph) {
    // The graph was not applied: keep the CSV the session had.
    registerEmbeddedCsv(prevCsv);
    useStore.setState({ csvName: prevCsv.name ?? null });
  }
  const mode = 'options' in file ? file.options?.['loss-mode'] : undefined;
  if (mode !== undefined) s.setLossMode(mode as LossMode);
  if (!file.params) return { ok: true, message: null };
  const after = useStore.getState();
  if (!after.analysis.trainable) {
    return { ok: true, message: 'The saved weights were not loaded because the graph has issues.' };
  }
  const { params, dropped } = paramsFromJson(file.params, after.analysis);
  // Reset returns to these values (nodes without an entry are drawn from the seed).
  after.setStartParams(Object.keys(params).length > 0 ? params : null);
  if (!after.loadHost(params)) {
    return {
      ok: true,
      message: 'The saved weights were not loaded because the model could not be built.',
    };
  }
  if (dropped.length === 0) return { ok: true, message: null };
  const shown = dropped.slice(0, 3).map((d) => `"${d}"`);
  const names =
    dropped.length > 3 ? `${shown.join(', ')} and ${dropped.length - 3} more` : shown.join(', ');
  return {
    ok: true,
    message: `Saved weights for ${names} did not fit this graph and were left out; those layers start fresh.`,
  };
}

/** Downloads `text` as a file through a Blob and an object URL, which is revoked afterwards. */
function download(text: string, name: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

/** Save and Load in the top bar (SPEC "Save and presets"). */
export function FileMenu() {
  const hasHost = useStore((s) => s.host !== null);
  const [withWeights, setWithWeights] = useState(true);
  const [note, setNote] = useState<{ ok: boolean; message: string } | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const showCopy = useUiShown('file-copy-link');

  async function copyLink(): Promise<void> {
    try {
      const base = window.location.origin + window.location.pathname;
      const value = await encodeShare(saveText(withWeights), base.length);
      if (value === null) {
        setNote({ ok: false, message: SHARE_TOO_LARGE });
        return;
      }
      await navigator.clipboard.writeText(`${base}#${value}`);
      setNote({ ok: true, message: 'Link copied.' });
    } catch {
      setNote({ ok: false, message: 'The link could not be copied.' });
    }
  }

  async function onFile(file: File | undefined): Promise<void> {
    if (!file) return;
    let text: string;
    try {
      text = await file.text();
    } catch {
      setNote({ ok: false, message: 'This file could not be read.' });
      return;
    }
    const r = loadText(text);
    setNote(r.message ? { ok: r.ok, message: r.message } : null);
  }

  return (
    <div className={styles.row} data-testid="file-menu">
      <Popover label="File" ariaLabel="File" buttonTestId="file-button" panelTestId="file-panel">
        {(close) => (
          <>
            <button
              type="button"
              data-testid="file-save"
              onClick={() => {
                download(saveText(withWeights), SAVE_FILE_NAME);
                setNote(null);
              }}
            >
              Save
            </button>
            <label className={styles.check}>
              <input
                type="checkbox"
                data-testid="file-with-weights"
                checked={withWeights && hasHost}
                disabled={!hasHost}
                onChange={(e) => setWithWeights(e.target.checked)}
              />
              <span>Weights</span>
            </label>
            {showCopy && (
              <button type="button" data-testid="file-copy-link" onClick={() => void copyLink()}>
                Copy link
              </button>
            )}
            <button
              type="button"
              data-testid="file-load"
              onClick={() => {
                input.current?.click();
                close();
              }}
            >
              Load
            </button>
          </>
        )}
      </Popover>
      <input
        ref={input}
        type="file"
        accept=".json,application/json"
        hidden
        data-testid="file-input"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = ''; // the same file can be chosen again
          void onFile(f);
        }}
      />
      {note && (
        <div
          role={note.ok ? 'status' : 'alert'}
          data-testid="file-note"
          className={note.ok ? styles.note : styles.error}
        >
          <span>{note.message}</span>
          <button type="button" aria-label="Dismiss" onClick={() => setNote(null)}>
            ×
          </button>
        </div>
      )}
    </div>
  );
}
