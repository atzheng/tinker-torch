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
  type HostParams,
} from '@tinker/core';
import { create } from 'zustand';
import { useStore, type Store } from '../state/store.js';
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

/** What the app had before a lesson took the store. */
const KEPT = [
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
  'preset',
  'show',
  'startParams',
  'promptDismissed',
  'csvName',
  'pins',
  'plotPrediction',
  'lossMode',
  'viewTab',
  'grain',
] as const satisfies readonly (keyof Store)[];

let held: { state: Pick<Store, (typeof KEPT)[number]>; host: HostParams | null } | null = null;
let generation = 0;

function setAside(): void {
  const s = useStore.getState();
  const state = Object.fromEntries(KEPT.map((k) => [k, s[k]])) as Pick<
    Store,
    (typeof KEPT)[number]
  >;
  held = { state, host: s.host };
}

function putBack(): void {
  if (!held) return;
  const { state, host } = held;
  held = null;
  const s = useStore.getState();
  s.pause();
  s.setRunSeed(state.graph.train.seed);
  useStore.setState({ ...state, loadEpoch: s.loadEpoch + 1, selection: null, error: null });
  // The weights go back as they were; the loss history of the run does not.
  if (!host || !useStore.getState().loadHost(host)) useStore.getState().freshRun();
}

/** Loads the model into the store as a new page: empty history, the file's seed and start values. */
function loadModel(file: Parameters<typeof loadParsed>[0]): string | null {
  useStore.getState().pause();
  if (!held) setAside();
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
    selection: null,
    plotPrediction: null,
    grain: 'layer',
    viewTab: effectiveTab(s.show?.tab ?? 'model', s.show?.ui),
  });
  // Weights left over under the same node ids must not show through.
  useStore.getState().freshRun();
  return r.message;
}

/** Shows the lesson `slug`. A later call (or `closeLesson`) makes a slower load give up. */
export async function openLesson(slug: string): Promise<void> {
  const key = ++generation;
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
