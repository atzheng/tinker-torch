// @vitest-environment jsdom
import { act, createElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeAll, beforeEach, expect, test, vi } from 'vitest';
import { connect, deleteEdge, parseFile, setLinearOut, type HostParams } from '@tinker/core';
import scalar from '../src/presets/scalar.json';
import { loadEngine } from '../src/engine.js';
import { CODE_PARAMS_MS, useCodeParams } from '../src/code/useCodeParams.js';
import { useAnalysis } from '../src/state/derived.js';
import { useStore } from '../src/state/store.js';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { loadParsed } from '../src/topbar/FileMenu.js';
import { mlpGraph } from './mlpGraph.js';

const env = globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean };
const s = () => useStore.getState();
/** Every value the hook returned, one entry per render. */
let seen: (HostParams | undefined)[] = [];
let root: Root | null = null;

function Probe() {
  seen.push(useCodeParams(useAnalysis()));
  return null;
}
const last = () => seen[seen.length - 1];
const weights = (h: HostParams | undefined | null, id = 'lin1') => Array.from(h?.[id]?.W ?? []);
const mount = () => {
  root = createRoot(document.createElement('div'));
  act(() => root?.render(createElement(Probe)));
};

beforeAll(async () => {
  env.IS_REACT_ACT_ENVIRONMENT = true;
  await loadEngine();
}, 60000);

beforeEach(() => {
  env.IS_REACT_ACT_ENVIRONMENT = true;
  s().pause();
  s().loadGraph(mlpGraph());
  s().reset();
  seen = [];
});

afterEach(() => {
  env.IS_REACT_ACT_ENVIRONMENT = true;
  s().pause();
  act(() => root?.unmount());
  root = null;
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

/** A running state whose frames are driven by hand: rAF never fires on its own. */
function startRunning() {
  vi.useFakeTimers();
  vi.stubGlobal('requestAnimationFrame', () => 1);
  vi.stubGlobal('cancelAnimationFrame', () => {});
  mount();
  act(() => s().run());
  expect(s().running).toBe(true);
}
/** What a training frame does to the store: a new host, nothing else definite. */
function trainingFrame(value: number) {
  const host = { ...s().host, lin1: { W: new Float32Array(weights(s().host).map(() => value)) } };
  act(() => useStore.setState({ host: host as HostParams }));
}

test('a hand edit while running is taken at once', () => {
  startRunning();
  const W = new Float32Array(weights(s().host).map(() => 7));
  act(() => {
    expect(s().writeParams('lin1', { W })).toBe(true);
  });
  expect(weights(last())).toEqual(Array.from(W));
});

test('undoing a hand edit while running is taken at once', () => {
  mount();
  const before = weights(s().host);
  act(() => {
    const edit = beginWeightEdit({ kind: 'W', node: 'lin1', i: 0, j: 0 });
    edit?.set(7);
    edit?.commit();
  });
  expect(weights(last())[0]).toBe(7);
  act(() => s().pause());
  vi.useFakeTimers();
  vi.stubGlobal('requestAnimationFrame', () => 1);
  vi.stubGlobal('cancelAnimationFrame', () => {});
  act(() => s().run());
  act(() => s().undo());
  expect(s().running).toBe(true);
  expect(weights(last())).toEqual(before);
});

test('a drag of a weight renders once per write, running or paused', () => {
  const drag = () => {
    const from = seen.length;
    for (let v = 1; v <= 5; v++) {
      const W = new Float32Array(weights(s().host).map(() => v));
      act(() => void s().writeParams('lin1', { W }));
    }
    return seen.length - from;
  };
  mount();
  const paused = drag();
  vi.useFakeTimers();
  vi.stubGlobal('requestAnimationFrame', () => 1);
  vi.stubGlobal('cancelAnimationFrame', () => {});
  act(() => s().run());
  expect(drag()).toBe(paused);
});

test('training frames are taken at most every CODE_PARAMS_MS, also after a hand edit', () => {
  startRunning();
  const W = new Float32Array(weights(s().host).map(() => 7));
  act(() => void s().writeParams('lin1', { W }));
  const renders = seen.length;
  trainingFrame(1);
  trainingFrame(2);
  expect(seen.length).toBe(renders);
  act(() => void vi.advanceTimersByTime(CODE_PARAMS_MS));
  expect(weights(last())).toEqual(weights(s().host));
  expect(weights(last())[0]).toBe(2);
  expect(seen.length).toBe(renders + 1);
});

test('breaking and remaking a wire never shows the step-0 weights in between', async () => {
  for (let i = 0; i < 20; i++) s().stepOnce();
  mount();
  const trained = weights(s().host);
  const g = s().graph;
  const edge = g.edges.find((e) => e[1].startsWith('lin1'));
  if (!edge) throw new Error('no edge');
  act(() => s().apply(deleteEdge(g, g.edges.indexOf(edge))));
  expect(s().host).toBeNull();
  // outside act: React schedules renders as it does in the browser
  env.IS_REACT_ACT_ENVIRONMENT = false;
  seen = [];
  s().apply(connect(s().graph, edge[0], edge[1]));
  await new Promise((r) => setTimeout(r, 30));
  expect(seen.length).toBeGreaterThan(0);
  for (const v of seen) expect(weights(v)).toEqual(trained);
});

test('a change of shapes does not keep the old values', () => {
  for (let i = 0; i < 20; i++) s().stepOnce();
  mount();
  act(() => void s().apply(setLinearOut(s().graph, 'lin1', 3)));
  expect(weights(last())).toHaveLength(weights(s().host).length);
  expect(weights(last())).toEqual(weights(s().host));
});

test('Reset and a preset load show the new starting values', () => {
  for (let i = 0; i < 20; i++) s().stepOnce();
  mount();
  const trained = weights(s().host);
  act(() => s().reset());
  expect(weights(last())).toEqual(weights(s().host));
  expect(weights(last())).not.toEqual(trained);
  const r = parseFile({ ...scalar, params: { w1: 0, w2: 2, bias: 0.5 } });
  if (!r.ok) throw new Error(r.error);
  act(() => void loadParsed(r.file));
  expect([weights(last(), 'w1'), weights(last(), 'w2')]).toEqual([[0], [2]]);
});
