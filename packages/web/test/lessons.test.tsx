// @vitest-environment jsdom
import { afterAll, beforeAll, beforeEach, expect, test, vi } from 'vitest';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import {
  deleteEdge,
  buildCsv,
  embedCsv,
  hasTable,
  parseCsv,
  setSetting,
  type CsvBuild,
} from '@tinker/core';
import { CRASHED, LessonPage } from '../src/lessons/LessonPage.js';
import { defineLesson, type LessonDefinition } from '../src/lessons/kit/index.js';
import {
  KEPT,
  LOAD_FAILED,
  NOT_KEPT,
  unknownLesson,
  useLessonStore,
} from '../src/lessons/session.js';
import testModel from '../src/lessons/_test/model.json';
import { presetTitle } from '../src/presets/index.js';
import { parseRoute } from '../src/routes/lectureRoute.js';
import { startRouting, useRoute } from '../src/routes/useRoute.js';
import { useStore } from '../src/state/store.js';
import { loadBundled } from '../src/topbar/PresetMenu.js';
import { mlpGraph } from './mlpGraph.js';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** Extra lessons by slug, beside the real ones: broken and slow ones for these tests. */
const extra = vi.hoisted(() => new Map<string, () => Promise<{ default: unknown }>>());
vi.mock('../src/lessons/registry.js', async (original) => {
  const real = await original<typeof import('../src/lessons/registry.js')>();
  return { ...real, lessonLoader: (s: string) => extra.get(s) ?? real.lessonLoader(s) };
});

const lesson = (slug: string, over: Partial<LessonDefinition> = {}) =>
  defineLesson({ slug, title: slug, model: testModel, view: () => <p>{slug}</p>, ...over });
const add = (l: LessonDefinition) => extra.set(l.slug, async () => ({ default: l }));

const Throws = (): never => {
  throw new Error('boom');
};

const s = () => useStore.getState();
let root: Root;
let host: HTMLElement;
let stop: () => void;

function Page() {
  const route = useRoute();
  return route.kind === 'lesson' ? <LessonPage slug={route.slug} notice="small" /> : <p>app</p>;
}

/** Changes the hash as a link or back and forward do, and waits for a lesson load. */
async function go(hash: string): Promise<void> {
  await act(async () => {
    window.history.pushState(null, '', hash || '/');
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  });
  const route = parseRoute(hash);
  if (route.kind !== 'lesson') return;
  await act(() =>
    vi.waitFor(() => expect(useLessonStore.getState().current?.status).not.toBe('loading')),
  );
}

const text = () => (host.querySelector('main') ?? host.querySelector('p'))?.textContent ?? '';
const press = (key: string, more: KeyboardEventInit = {}) =>
  act(async () => {
    window.dispatchEvent(new KeyboardEvent('keydown', { key, ...more }));
  });

beforeAll(async () => {
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
  stop = startRouting();
  await act(async () => root.render(<Page />));
});
afterAll(() => {
  act(() => root.unmount());
  stop();
});
beforeEach(async () => {
  await go('');
  extra.clear();
  s().loadGraph(mlpGraph());
});

test('a lesson loads its model with an empty history, and leaving puts the work back', async () => {
  const edited = setSetting(s().graph, s().graph.nodes[0]?.id ?? '', 'label', 'mine');
  s().apply(edited.ok ? edited : { ok: true, graph: { ...s().graph } });
  const { graph, past, host: weights } = s();

  await go('#/lesson/_test');
  expect(text()).toContain('Test lesson');
  expect(s().preset?.title).toBe('Test lesson');
  expect(s().graph.nodes.map((n) => n.id)).toEqual(['bias', 'y', 'err', 'loss']);
  expect(s().host?.['bias']?.b?.[0]).toBe(0.5);
  expect(s().canUndo).toBe(false);
  await press('z', { metaKey: true });
  expect(s().preset?.title).toBe('Test lesson');

  await go('');
  expect(text()).toBe('app');
  expect(useLessonStore.getState().current).toBeNull();
  expect(s().graph).toBe(graph);
  expect(s().past).toEqual(past);
  expect(s().preset).toBeNull();
  expect(s().host).toEqual(weights);
});

test('a second visit and reload start the lesson again; undo works inside it, once per press', async () => {
  await go('#/lesson/_test');
  const changed = { ...s().graph, train: { ...s().graph.train, lr: 0.5 } };
  await act(async () => void s().apply({ ok: true, graph: changed }));
  await act(async () => void s().apply({ ok: true, graph: { ...changed } }));
  await press('z', { ctrlKey: true });
  expect(s().past).toHaveLength(1);

  await go('#/lectures');
  await go('#/lesson/_test');
  expect(s().graph.train.lr).toBe(0.15);
  expect(s().canUndo).toBe(false);
});

test('from a stage to a lesson and back keeps the stage; on to another stage loads it', async () => {
  await go('#/lecture1/stage1');
  const stage = s().graph;
  await go('#/lesson/_test');
  await go('#/lecture1/stage1'); // back
  expect(s().graph).toBe(stage);
  expect(window.location.hash).toBe('#/lecture1/stage1');
  await go('#/lesson/_test'); // forward
  expect(s().preset?.title).toBe('Test lesson');
  await go('#/lecture1/stage2');
  expect(window.location.hash).toBe('#/lecture1/stage2');
  expect(s().preset?.title).toBe(presetTitle('lecture1-stage2'));
  await act(async () => s().undo());
  expect(s().preset?.title).toBe(presetTitle('lecture1-stage1'));
});

test('one lesson to another and then away restores the work from before both', async () => {
  add(lesson('second'));
  loadBundled('linear');
  const { graph } = s();
  await go('#/lesson/_test');
  await go('#/lesson/second');
  expect(text()).toBe('second');
  await go('');
  expect(s().graph).toBe(graph);
});

test('an unknown slug, a bad model and a failed chunk each show one sentence', async () => {
  const { graph } = s();
  await go('#/lesson/nope');
  expect(text()).toContain(unknownLesson('nope'));
  expect(host.querySelector('a')?.getAttribute('href')).toBe('#/lectures');
  expect(s().graph).toBe(graph);

  add(lesson('bad-file', { model: { kind: 'other' } }));
  await go('#/lesson/bad-file');
  expect(text()).toContain("This lesson's model is not valid: This is not a Tinker file.");

  const open = { ...testModel.graph, edges: testModel.graph.edges.slice(1) };
  add(lesson('bad-graph', { model: { ...testModel, graph: open } }));
  await go('#/lesson/bad-graph');
  expect(text()).toContain("This lesson's model is not valid: ");

  vi.spyOn(console, 'error').mockImplementation(() => {});
  extra.set('offline', () => Promise.reject(new Error('chunk')));
  await go('#/lesson/offline');
  expect(text()).toContain(LOAD_FAILED);
  await go('');
  expect(s().graph).toBe(graph);
  vi.restoreAllMocks();
});

test('a throwing view shows one sentence, and another route recovers', async () => {
  vi.spyOn(console, 'error').mockImplementation(() => {});
  add(lesson('crash', { view: Throws }));
  await go('#/lesson/crash');
  expect(text()).toContain(CRASHED);
  await go('#/lesson/_test');
  expect(text()).toContain('Test lesson');
  await go('#/lesson/crash');
  await go('');
  expect(text()).toBe('app');
  vi.restoreAllMocks();
});

test('a lesson that arrives after the student has left changes nothing', async () => {
  let arrive = (_: { default: unknown }) => {};
  extra.set('slow', () => new Promise((r) => (arrive = r)));
  const { graph } = s();
  await act(async () => {
    window.history.pushState(null, '', '#/lesson/slow');
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  });
  expect(text()).toBe('Loading…');
  await go('#/lecture1/stage1');
  const stage = s().graph;
  await act(async () => arrive({ default: lesson('slow') }));
  expect(s().graph).toBe(stage);
  expect(s().past.at(-1)).toBe(graph);
  expect(useLessonStore.getState().current).toBeNull();
});

test('the lesson pages with no lesson on them leave the app alone under undo and Delete', async () => {
  vi.spyOn(console, 'error').mockImplementation(() => {});
  add(lesson('bad', { model: { kind: 'other' } }));
  add(lesson('crash', { view: Throws }));
  extra.set('offline', () => Promise.reject(new Error('chunk')));
  extra.set('slow', () => new Promise(() => {}));
  for (const slug of ['nope', 'bad', 'offline', 'crash', 'slow']) {
    await go('');
    s().loadGraph(mlpGraph());
    s().apply({ ok: true, graph: { ...s().graph, train: { ...s().graph.train, lr: 0.5 } } });
    s().selectNode(s().graph.nodes[1]?.id ?? '');
    if (slug === 'slow') {
      await act(async () => {
        window.history.pushState(null, '', '#/lesson/slow');
        window.dispatchEvent(new HashChangeEvent('hashchange'));
      });
    } else await go(`#/lesson/${slug}`);
    const { graph, past } = s();
    await press('z', { ctrlKey: true });
    await press('Delete');
    expect(s().graph, slug).toBe(graph);
    expect(s().past, slug).toBe(past);
  }
  vi.restoreAllMocks();
});

test('weights kept for an invalid graph come back with it', async () => {
  loadBundled('linear');
  const node = Object.keys(s().host ?? {})[0] ?? '';
  const W = new Float32Array(s().host?.[node]?.W?.length ?? 0).fill(7);
  expect(s().loadHost({ [node]: { ...s().host?.[node], W } })).toBe(true);
  const broken = deleteEdge(s().graph, 0);
  s().apply(broken);
  expect(s().host).toBeNull();
  await go('#/lesson/_test');
  await go('');
  await act(async () => s().undo());
  expect(s().host?.[node]?.W).toEqual(W);
});

test('panel toggles survive a lesson', async () => {
  loadBundled('linear');
  const epoch = s().loadEpoch;
  s().setOptionEdit('truth-toggle', true, epoch);
  const edits = s().optionEdits;
  await go('#/lesson/_test');
  s().setOptionEdit('truth-toggle', false, s().loadEpoch);
  await go('');
  expect(s().loadEpoch).toBe(epoch);
  expect(s().optionEdits).toBe(edits);
});

test('a dataset still loading when a lesson opens does not land in the lesson', async () => {
  expect(hasTable('wine')).toBe(false);
  const loading = s().chooseSet('wine');
  await go('#/lesson/_test');
  await act(() => loading);
  expect(s().graph.data.set).toBe('delivery_late');
  expect(s().past).toHaveLength(0);
});

const csv = (name: string, rows: string): CsvBuild => {
  const r = parseCsv(`${name},y\n${rows}`);
  if (!r.ok) throw new Error(r.error);
  const b = buildCsv(r.csv, { target: 1, inputs: [0], kind: 'regression' });
  if (!b.ok) throw new Error(b.error);
  return b;
};

test("a lesson's embedded CSV does not replace the session's", async () => {
  const q = Array.from({ length: 10 }, (_, i) => i);
  const theirs = {
    kind: 'binary',
    features: ['q'],
    target: 'y',
    classes: ['a', 'b'],
    x: q.map((i) => [i]),
    y: q.map((i) => i % 2),
  };
  const graph = { ...testModel.graph, data: { ...testModel.graph.data, set: 'csv' } };
  add(lesson('table', { model: { ...testModel, graph, csv: theirs } }));
  // None open before: none open after.
  expect(hasTable('csv')).toBe(false);
  await go('#/lesson/table');
  expect(text()).toBe('table');
  expect(hasTable('csv')).toBe(true);
  await go('');
  expect(hasTable('csv')).toBe(false);
  expect(s().csvName).toBeNull();
  // One open, the app on another set.
  s().openCsv(csv('mine', q.map((i) => `${i},${i + 1}`).join('\n')), 'mine.csv');
  s().setData({ set: 'line' });
  const mine = embedCsv(s().csvName);
  await go('#/lesson/table');
  await go('');
  expect(s().csvName).toBe('mine.csv');
  expect(embedCsv(s().csvName)).toEqual(mine);
});

test('the next Reset after a lesson draws new weights', async () => {
  s().reset();
  const before = s().host;
  await go('#/lesson/_test');
  await go('');
  expect(s().host).toEqual(before);
  s().reset();
  expect(s().host).not.toEqual(before);
});

test('every piece of store data is set aside or deliberately not kept', () => {
  const data = Object.entries(s())
    .filter(([, v]) => typeof v !== 'function')
    .map(([k]) => k);
  const listed = [...KEPT, ...Object.keys(NOT_KEPT)];
  expect(data.filter((k) => !listed.includes(k))).toEqual([]);
  expect(listed.filter((k) => !data.includes(k))).toEqual([]);
  expect(new Set(listed).size).toBe(listed.length);
});
