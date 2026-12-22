// @vitest-environment jsdom
/** The app's 1-D loss curve: when its explored interval starts afresh (tinker-dk2). */
import { afterEach, beforeAll, beforeEach, expect, test, vi } from 'vitest';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { loadEngine } from '../src/engine.js';
import { LossCurve1D } from '../src/results/LossCurve1D.js';
import { useStore } from '../src/state/store.js';
import { loadBundled } from '../src/topbar/PresetMenu.js';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
(globalThis as { ResizeObserver?: unknown }).ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
window.matchMedia = ((q: string) => ({
  matches: false,
  media: q,
  addEventListener() {},
  removeEventListener() {},
})) as unknown as typeof window.matchMedia;
HTMLCanvasElement.prototype.getContext = (() =>
  null) as unknown as typeof HTMLCanvasElement.prototype.getContext;

const s = () => useStore.getState();

beforeAll(async () => {
  await loadEngine();
}, 60000);

/** The last values the panel asked the engine for: the sweep, then the current value. */
let swept: number[] = [];
let original: ReturnType<typeof s>['lossCurve'];
let unmount: () => void;
let panel: HTMLElement;

beforeEach(() => {
  s().pause();
  loadBundled('intercept-prob');
  swept = [];
  original = s().lossCurve;
  useStore.setState({
    lossCurve: (axis, values) => {
      swept = Array.from(values);
      return original(axis, values);
    },
  });
  panel = document.createElement('div');
  document.body.appendChild(panel);
  const root = createRoot(panel);
  act(() => root.render(<LossCurve1D />));
  unmount = () => act(() => root.unmount());
  exploredOn();
});

afterEach(() => {
  unmount();
  useStore.setState({ lossCurve: original });
  vi.restoreAllMocks();
});

/** A preset brings its own options, so tick the box again after a load. */
function exploredOn(): void {
  const box = panel.querySelector<HTMLInputElement>('[data-testid="loss-1d-explored"]');
  if (!box?.checked) act(() => box?.click());
}

const bias = () => s().host?.bias?.b?.[0] ?? Number.NaN;

/** A drag as the app makes it: one edit, one commit. */
function handDrag(to: number): void {
  const edit = beginWeightEdit({ kind: 'bias', node: 'bias' });
  act(() => void edit?.set(to, true));
  act(() => edit?.commit());
}

/** The painted interval (the sweep without the last entry, the dot). */
function painted(): [number, number] | null {
  const sweep = swept.slice(0, -1);
  return sweep.length ? [sweep[0] as number, sweep[sweep.length - 1] as number] : null;
}

function expectPainted(lo: number, hi: number): void {
  const p = painted();
  expect(p?.[0]).toBeCloseTo(lo, 4);
  expect(p?.[1]).toBeCloseTo(hi, 4);
}

test('two hand drags paint one interval covering both', () => {
  const start = bias();
  handDrag(start - 1);
  handDrag(start + 0.5);
  expectPainted(start - 1, start + 0.5);
});

/** Two drags, so there is an interval to keep or to forget. */
function explore(): [number, number] {
  const start = bias();
  handDrag(start - 1);
  handDrag(start + 0.5);
  expectPainted(start - 1, start + 0.5);
  return [start - 1, start + 0.5];
}

/** Afresh: one visited value, so nothing is painted; a new drag paints only its own stretch. */
function expectForgotten(): void {
  expect(painted()).toBeNull();
  const from = bias();
  handDrag(from + 0.25);
  expectPainted(from, from + 0.25);
}

test('undo and redo of hand edits keep the interval', () => {
  const [lo, hi] = explore();
  act(() => s().undo());
  expect(bias()).toBeCloseTo(lo, 4);
  expectPainted(lo, hi);
  act(() => s().undo());
  expectPainted(lo, hi);
  act(() => s().redo());
  act(() => s().redo());
  expectPainted(lo, hi);
});

test('moving a piece, then editing, keeps the interval', () => {
  const [lo] = explore();
  act(() => {
    const graph = s().graph;
    s().apply({ ok: true, graph: { ...graph, positions: { bias: [10, 20] } } });
  });
  handDrag(lo + 3);
  expectPainted(lo, lo + 3);
});

test('a learning rate change and Restore best keep the interval', () => {
  const [lo, hi] = explore();
  act(() => s().setLearningRate(s().graph.train.lr / 2));
  expectPainted(lo, hi);
  act(() => s().stepOnce());
  act(() => s().restoreBest());
  const p = painted() as [number, number];
  expect(p[0]).toBeLessThanOrEqual(lo + 1e-4);
  expect(p[1]).toBeGreaterThanOrEqual(hi - 1e-4);
});

test('Reset starts afresh, also when no step was taken', () => {
  explore();
  expect(s().step).toBe(0);
  act(() => s().reset());
  expectForgotten();
});

test('New random start starts afresh', () => {
  explore();
  act(() => s().randomStart());
  expectForgotten();
});

test('loadHost (a pinned run) starts afresh', () => {
  explore();
  act(() => void s().loadHost(s().host ?? {}));
  expectForgotten();
});

test('a data change starts afresh, and so does its undo', () => {
  explore();
  act(() => s().resample());
  expectForgotten();
  act(() => s().undo()); // the drag in expectForgotten
  act(() => s().undo()); // the resample
  expectForgotten();
});

test('a load starts afresh, and so do undo and redo across it', () => {
  explore();
  // the same preset again: identical graph content, a different run
  act(() => void loadBundled('intercept-prob'));
  exploredOn();
  expect(painted()).toBeNull();
  const from = bias();
  handDrag(from + 0.25);
  act(() => s().undo()); // the drag: same run
  expectPainted(from, from + 0.25);
  act(() => s().undo()); // across the load
  exploredOn();
  expect(painted()).toBeNull();
  act(() => s().redo()); // and back
  exploredOn();
  expectForgotten();
});

test('another parameter on the axis starts afresh', () => {
  act(() => void loadBundled('linear'));
  exploredOn();
  const pick = () => panel.querySelector<HTMLSelectElement>('[data-testid="loss-1d-axis"]');
  const choose = (value: string) =>
    act(() => {
      const el = pick() as HTMLSelectElement;
      el.value = value;
      el.dispatchEvent(new Event('change', { bubbles: true }));
    });
  const keys = Array.from(pick()?.options ?? [], (o) => o.value);
  expect(keys.length).toBeGreaterThan(1);
  const [node] = (keys[0] as string).split(':');
  act(() => {
    const e = beginWeightEdit({ kind: 'W', node: node as string, i: 0, j: 0 });
    e?.set((e.start as number) + 1);
    e?.commit();
  });
  expect(painted()).not.toBeNull();
  choose(keys[1] as string);
  expect(painted()).toBeNull();
  choose(keys[0] as string);
  expect(painted()).toBeNull();
});

test('after many edits the range holds every value visited and only as much as needed', () => {
  const start = bias();
  const seen = [start];
  for (let i = 1; i <= 30; i++) {
    const to = start + (i % 2 ? i : -i) * 0.3;
    handDrag(to);
    seen.push(to);
  }
  const lo = Math.min(...seen);
  const hi = Math.max(...seen);
  expectPainted(lo, hi);
  act(() => panel.querySelector<HTMLInputElement>('[data-testid="loss-1d-explored"]')?.click());
  const p = painted() as [number, number];
  expect(p[0]).toBeLessThanOrEqual(lo + 1e-4);
  expect(p[1]).toBeGreaterThanOrEqual(hi - 1e-4);
  expect(p[1] - p[0]).toBeLessThan(2.5 * (hi - lo));
});
