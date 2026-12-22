/**
 * Opening and leaving lessons (CONTRACTS.md section 12, "Lessons"). A lesson borrows the store:
 * opening one sets the app's own work aside and loads the lesson's model with an empty history;
 * leaving puts the work back. Driven by the router (`routes/useRoute.ts`), not by React.
 */
import {
  effectiveTab,
  hasTable,
  isRealSet,
  loadRealSet,
  parseFile,
  resolveEdge,
  saveCsvRegistry,
  type Graph,
  type HostParams,
} from '@tinker/core';
import { create } from 'zustand';
import { useStore, type Store } from '../state/store.js';
import type { SavedRun } from '../state/trainSlice.js';
import { loadParsed } from '../topbar/FileMenu.js';
import type { LessonDefinition } from './kit/index.js';
import { lessonLoader } from './registry.js';

export type LessonState =
  | { slug: string; key: number; status: 'loading' }
  | { slug: string; key: number; status: 'ready'; lesson: LessonDefinition }
  | { slug: string; key: number; status: 'failed'; message: string };

export const useLessonStore = create<{ current: LessonState | null }>()(() => ({ current: null }));

export const LOAD_FAILED = 'This lesson could not be loaded. Reload the page and try again.';
export const unknownLesson = (slug: string): string => `There is no lesson called "${slug}".`;
export const INVALID_MODEL = "This lesson's model is not valid: ";

/** The app's own data, set aside while a lesson has the store and put back afterwards. */
export const KEPT = [
  'graph',
  'past',
  'future',
  'pastPresets',
  'futurePresets',
  'pastShows',
  'futureShows',
  'pastStarts',
  'futureStarts',
  'canUndo',
  'canRedo',
  'loadEpoch',
  'preset',
  'show',
  'startParams',
  'promptDismissed',
  'optionEdits',
  'csvName',
  'lossMode',
  'speed',
  'viewTab',
  'grain',
  'weightsOf',
  'plotPrediction',
  'pins',
  'panelOrder',
  'panelWeights',
  'panelRowWeights',
  'regionSizes',
] as const satisfies readonly (keyof Store)[];

type DataKey = {
  // eslint-disable-next-line @typescript-eslint/no-unsafe-function-type -- every action
  [K in keyof Store]: Store[K] extends Function ? never : K;
}[keyof Store];

/**
 * The rest of the store's data, and why it is not set aside. A new field must be added here or to
 * `KEPT` (the type and `test/lessons.test.tsx` both say so).
 */
export const NOT_KEPT: Record<Exclude<DataKey, (typeof KEPT)[number]>, string> = {
  dataset: 'sampled again from graph.data',
  dataInfo: 'sampled again from graph.data',
  analysis: 'computed again from the graph',
  trainIssue: 'computed again from the graph',
  canTrain: 'computed again from the graph',
  probIssue: 'computed again from the graph and weights',
  probOffRange: 'computed again from the graph and weights',
  liveLoss: 'computed again from the graph and weights',
  exampleStats: 'computed again from the graph and weights',
  host: 'published from the weights of the run, which saveRun keeps',
  diverged: 'kept by saveRun',
  engineStatus: 'belongs to the one engine, not to a graph',
  running: 'the loop is stopped on entering and leaving',
  runId: 'a counter of runs; only its changes are read',
  step: 'the loss history of the run is not kept',
  trainLoss: 'the loss history of the run is not kept',
  valLoss: 'the loss history of the run is not kept',
  history: 'the loss history of the run is not kept',
  best: 'the loss history of the run is not kept',
  stepLog: 'the loss history of the run is not kept',
  error: 'a passing notice',
  selection: 'cleared on entering and leaving',
  bareCanvases: 'counts the canvases on screen',
  fresh: 'a 300 ms fade-in',
  handEdits: 'a counter of hand edits; only its changes are read',
};

let held: {
  state: Pick<Store, (typeof KEPT)[number]>;
  run: SavedRun;
  restoreCsv: () => void;
} | null = null;
let generation = 0;

function setAside(): void {
  const s = useStore.getState();
  const state = Object.fromEntries(KEPT.map((k) => [k, s[k]])) as Pick<
    Store,
    (typeof KEPT)[number]
  >;
  held = { state, run: s.saveRun(), restoreCsv: saveCsvRegistry() };
}

function putBack(): void {
  if (!held) return;
  const { state, run, restoreCsv } = held;
  held = null;
  useStore.getState().pause();
  restoreCsv(); // before the graph, whose data may be sampled from it
  useStore.setState({ ...state, selection: null, error: null });
  useStore.getState().restoreRun(run);
}

/** Loads the model into the store as a new page: empty history, the file's seed and start values. */
function loadModel(file: Parameters<typeof loadParsed>[0]): string | null {
  useStore.getState().pause();
  if (held)
    held.restoreCsv(); // from one lesson to another: not the first one's table
  else setAside();
  useStore.setState({ lossMode: 'mean' }); // a preset's `loss-mode` option overrides it
  const r = loadParsed(file);
  if (!r.ok) return r.message ?? 'The file could not be opened.';
  const s = useStore.getState();
  if (!s.analysis.trainable) {
    return s.analysis.issues[0]?.message ?? 'The graph cannot be trained.';
  }
  // Undo must never leave the lesson.
  useStore.setState({
    past: [],
    future: [],
    pastPresets: [],
    futurePresets: [],
    pastShows: [],
    futureShows: [],
    pastStarts: [],
    futureStarts: [],
    canUndo: false,
    canRedo: false,
    pins: [],
    optionEdits: null,
    weightsOf: null,
    selection: null,
    plotPrediction: null,
    grain: 'layer',
    viewTab: effectiveTab(s.show?.tab ?? 'model', s.show?.ui),
  });
  return r.message;
}

/**
 * The wires as resolved ports, sorted by the input they feed: the edits append a wire at the end
 * of the list, so the same model can list its wires in another order. Wires into one input keep
 * theirs (a variadic input's order is part of the model).
 */
export function canonicalEdges({ nodes, edges }: Graph): [string, string][] {
  return edges
    .map((edge): [string, string] => {
      const r = resolveEdge(nodes, edge);
      return r.ok ? [r.from.node, `${r.to.node}.${r.to.port}`] : [edge[0], edge[1]];
    })
    .sort(([, a], [, b]) => (a < b ? -1 : a > b ? 1 : 0));
}

/** A graph as text that is equal for two graphs that look and compute the same. */
export function graphKey(graph: Graph): string {
  const pin = (ref: string) => ref.replace(/\.out$/, '');
  const value = {
    ...graph,
    edges: canonicalEdges(graph),
    predictions: graph.predictions.map(pin),
    loss: graph.loss && pin(graph.loss),
  };
  // Keys sorted: a setting changed and changed back moves to the end of its piece.
  return JSON.stringify(value, (_, v: unknown) =>
    v !== null && typeof v === 'object' && !Array.isArray(v)
      ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => (a < b ? -1 : 1)))
      : v,
  );
}

/** The open lesson as it opened: what `resetLesson` goes back to. */
let opening: {
  file: Parameters<typeof loadParsed>[0];
  graph: Graph;
  key: string;
  host: HostParams | null;
} | null = null;

const sameValues = (a: Float32Array | undefined, b: Float32Array | undefined): boolean =>
  a === b ||
  (a !== undefined && b !== undefined && a.length === b.length && a.every((v, i) => v === b[i]));

/**
 * Whether the model and its parameters are as the open lesson loaded them (true with no lesson:
 * there is nothing to reset). Selection, undo history and what a `LossCurve` painted do not count.
 */
export function atLessonStart(graph: Graph, host: HostParams | null): boolean {
  if (!opening) return true;
  // An undo gives back the very object; a reset, or an edit taken back, an equal one.
  if (graph !== opening.graph && graphKey(graph) !== opening.key) return false;
  const start = opening.host;
  if (!start || !host) return start === host;
  const ids = Object.keys(start);
  return (
    ids.length === Object.keys(host).length &&
    ids.every(
      (id) => sameValues(start[id]?.W, host[id]?.W) && sameValues(start[id]?.b, host[id]?.b),
    )
  );
}

/**
 * Back to the lesson as it opened: the file's graph and the start values, with a fresh run from the
 * file's seed. It is a load of the model, so it is one undo step, and undoing it gives back the
 * student's graph and weights (with the steps before it). Unlike the app's Reset (`trainSlice.reset`),
 * which keeps the graph and draws a new seed. Nothing happens when already at the start. A hand
 * edit still open must be ended first (the caller's job).
 */
export function resetLesson(): void {
  const { graph, host, select } = useStore.getState();
  if (!opening || atLessonStart(graph, host)) return;
  select(null);
  loadParsed(opening.file);
}

/** Shows the lesson `slug`. A later call (or `closeLesson`) makes a slower load give up. */
export async function openLesson(slug: string): Promise<void> {
  const key = ++generation;
  opening = null;
  const fail = (message: string) =>
    useLessonStore.setState({ current: { slug, key, status: 'failed', message } });
  useLessonStore.setState({ current: { slug, key, status: 'loading' } });
  useStore.getState().pause();
  const loader = lessonLoader(slug);
  if (!loader) return void fail(unknownLesson(slug));
  try {
    const lesson = (await loader()).default;
    if (key !== generation) return;
    const parsed = parseFile(lesson.model);
    if (!parsed.ok) return void fail(INVALID_MODEL + parsed.error);
    const { set } = parsed.file.graph.data;
    if (isRealSet(set) && set !== 'csv' && !hasTable(set)) {
      await loadRealSet(set);
      if (key !== generation) return;
    }
    const problem = loadModel(parsed.file);
    if (problem) return void fail(INVALID_MODEL + problem);
    const { graph, host } = useStore.getState();
    opening = { file: parsed.file, graph, key: graphKey(graph), host };
    useLessonStore.setState({ current: { slug, key, status: 'ready', lesson } });
  } catch (e) {
    console.error(e);
    if (key === generation) fail(LOAD_FAILED);
  }
}

/** Leaves the lesson, if any, and gives the app its own work back. */
export function closeLesson(): void {
  generation += 1;
  // The view goes first, so it never renders the app's own graph.
  useLessonStore.setState({ current: null });
  opening = null;
  putBack();
}

/** Keeps the open lesson in step with the route's slug (null: not a lesson route). */
export function syncLesson(slug: string | null): void {
  const current = useLessonStore.getState().current;
  if (slug === null) {
    if (current || held) closeLesson();
  } else if (current?.slug !== slug) {
    void openLesson(slug);
  }
}
