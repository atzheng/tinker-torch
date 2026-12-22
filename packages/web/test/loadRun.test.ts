// @vitest-environment jsdom
import { beforeAll, beforeEach, expect, test } from 'vitest';
import { parseFile, type Graph } from '@tinker/core';
import scalar from '../src/presets/scalar.json';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { loadEngine } from '../src/engine.js';
import { bundledPreset } from '../src/presets/index.js';
import { useStore } from '../src/state/store.js';
import { loadParsed } from '../src/topbar/FileMenu.js';
import { mlpGraph } from './mlpGraph.js';

const s = () => useStore.getState();

beforeAll(async () => {
  await loadEngine();
}, 60000);

beforeEach(() => {
  s().pause();
  s().loadGraph(mlpGraph());
  s().reset();
});

function file(extra: object = {}) {
  const r = parseFile({ ...scalar, ...extra });
  if (!r.ok) throw new Error(r.error);
  return r.file;
}
const seeded = (seed: number) =>
  file({ graph: { ...scalar.graph, train: { ...scalar.graph.train, seed } } });
const values = () =>
  Object.fromEntries(
    Object.entries(s().host ?? {}).map(([id, l]) => [
      id,
      [...Array.from(l.W ?? []), ...Array.from(l.b ?? [])],
    ]),
  );
const run = () => ({
  values: values(),
  step: s().step,
  history: s().history.length,
  best: s().best?.step,
  train: s().trainLoss,
});
const train = (n = 20) => {
  for (let i = 0; i < n; i++) s().stepOnce();
};
const fresh = { step: 0, history: 0, best: 0, train: null };

test.each([
  ['the same file', () => file()],
  ['a file with another seed', () => seeded(7)],
])('%s without params is a new run from its seed', (_, next) => {
  loadParsed(next());
  const seededValues = values();
  loadParsed(file());
  train();
  expect(values()).not.toEqual(seededValues);
  loadParsed(next());
  expect(run()).toEqual({ values: seededValues, ...fresh });
});

test('the same parsed object loaded twice is a new run, also after pieces were moved', () => {
  const f = file();
  loadParsed(f);
  const seededValues = values();
  train();
  s().apply({ ok: true, graph: { ...s().graph, positions: { w1: [1, 2] } } as Graph });
  loadParsed(f);
  expect(run()).toEqual({ values: seededValues, ...fresh });
});

test('a bundled lecture stage after a trained one with the same ids starts fresh', () => {
  const load = (n: string) => {
    const f = bundledPreset(n);
    if (!f) throw new Error(n);
    loadParsed(f);
  };
  load('lecture1-stage3');
  const seededValues = values();
  load('lecture1-stage2');
  train();
  load('lecture1-stage3');
  expect(run()).toEqual({ values: seededValues, ...fresh, best: undefined }); // no val split
});

test('partial params: the other nodes come from the seed, not from the trained weights', () => {
  loadParsed(file());
  const seededValues = values();
  train();
  loadParsed(file({ params: { bias: 3 } }));
  expect(run()).toEqual({ values: { ...seededValues, bias: [3] }, ...fresh });
});

test('a load stops a running model', () => {
  loadParsed(file());
  s().run();
  loadParsed(file());
  expect(s().running).toBe(false);
  s().run();
  s().undo();
  expect(s().running).toBe(false);
});

test.each([
  ['without params', {}],
  ['with params', { params: { w1: 9, w2: 9, bias: 9 } }],
])('undo of a load %s gives the trained run back, redo the loaded one', (_, extra) => {
  loadParsed(file());
  train();
  const a = run();
  loadParsed(file(extra));
  const b = run();
  s().undo();
  expect(run()).toEqual(a);
  s().redo();
  expect(run()).toEqual(b);
  train(3); // and each side keeps what was done on it
  const b2 = run();
  s().undo();
  expect(run()).toEqual(a);
  train(2);
  const a2 = run();
  s().redo();
  expect(run()).toEqual(b2);
  s().undo();
  expect(run()).toEqual(a2);
});

test('undo of a load of a different model restores its weights', () => {
  train();
  const before = run();
  loadParsed(file());
  s().undo();
  expect(run()).toEqual(before);
  s().redo();
  s().undo();
  expect(run()).toEqual(before);
});

test('a hand edit made before a load can be undone after undoing the load', () => {
  s().reset();
  const start = values();
  const edit = beginWeightEdit({ kind: 'W', node: 'lin1', i: 0, j: 2 });
  edit?.set(0.5);
  edit?.commit();
  const edited = values();
  expect(edited).not.toEqual(start);
  loadParsed(file());
  s().reset();
  s().undo();
  expect(values()).toEqual(edited);
  s().undo();
  expect(values()).toEqual(start);
});

test('an invalid loaded graph does not keep the old weights', () => {
  loadParsed(file());
  const seededValues = values();
  train();
  const broken = { ...scalar.graph, edges: scalar.graph.edges.slice(1) };
  const r = loadParsed(file({ graph: broken, params: { bias: 3 } }));
  expect(r.message).toContain('not loaded');
  expect([s().host, s().step, s().history.length]).toEqual([null, 0, 0]);
  const g = s().graph;
  s().apply({ ok: true, graph: { ...g, edges: scalar.graph.edges as Graph['edges'] } });
  expect(values()).toEqual(seededValues);
});
