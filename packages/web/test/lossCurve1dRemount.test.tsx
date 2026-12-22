// @vitest-environment jsdom
/** The 1-D loss curve across a tab switch, which unmounts the panel (tinker-oo0). */
import { afterEach, beforeAll, beforeEach, expect, test } from 'vitest';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { loadEngine } from '../src/engine.js';
import { closeLesson, openLesson } from '../src/lessons/session.js';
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
let unmount: (() => void) | null = null;
let panel: HTMLElement;

function mount(): void {
  panel = document.createElement('div');
  document.body.appendChild(panel);
  const root = createRoot(panel);
  act(() => root.render(<LossCurve1D />));
  unmount = () => {
    act(() => root.unmount());
    panel.remove();
    unmount = null;
  };
}

/** A preset that shows the panel, with 'Explored only' offered and ticked. */
function load(slug: string): void {
  act(() => void loadBundled(slug));
  show();
}

function show(): void {
  act(() =>
    useStore.setState({ show: { ui: ['panel-loss-1d', 'loss-1d-explored', 'loss-1d-axis'] } }),
  );
  act(() => s().setOptionEdit('loss-1d-explored', true, s().loadEpoch));
}

beforeEach(() => {
  s().pause();
  swept = [];
  original = s().lossCurve;
  useStore.setState({
    lossCurve: (axis, values) => {
      swept = Array.from(values);
      return original(axis, values);
    },
  });
  load('intercept-prob');
  mount();
});

afterEach(() => {
  unmount?.();
  s().pause();
  useStore.setState({ lossCurve: original });
});

const bias = () => s().host?.bias?.b?.[0] ?? Number.NaN;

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

/** Switch away, do something, switch back. */
function away(fn: () => void): void {
  unmount?.();
  fn();
  swept = [];
  mount();
}

test('the interval survives a tab switch, with the edits made meanwhile', () => {
  const start = bias();
  handDrag(start - 1);
  away(() => {
    handDrag(start + 2);
    handDrag(start);
  });
  expectPainted(start - 1, start + 2);
  away(() => {});
  expectPainted(start - 1, start + 2);
});

test('training while the panel is away counts', () => {
  const start = bias();
  let end = start;
  away(() => {
    act(() => {
      for (let i = 0; i < 5; i++) s().stepOnce();
    });
    end = bias();
    handDrag(start); // back, so only the visited values tell how far it went
  });
  expect(end).not.toBeCloseTo(start, 3);
  expectPainted(Math.min(start, end), Math.max(start, end));
});

function expectForgotten(): void {
  expect(painted()).toBeNull();
  const from = bias();
  handDrag(from + 0.25);
  expectPainted(from, from + 0.25);
}

test.each([
  ['Reset', () => s().reset()],
  ['New random start', () => s().randomStart()],
  ['loadHost', () => void s().loadHost(s().host ?? {})],
  ['a data change', () => s().resample()],
  [
    'a load',
    () => {
      loadBundled('intercept-prob');
      show();
    },
  ],
])('%s while the panel is away starts afresh', (_, change) => {
  handDrag(bias() - 1);
  away(() => act(change));
  expectForgotten();
});

test('every parameter is tracked while away, and picking another one starts it afresh', () => {
  load('linear');
  const pick = () => panel.querySelector<HTMLSelectElement>('[data-testid="loss-1d-axis"]');
  const keys = () => Array.from(pick()?.options ?? [], (o) => o.value);
  const choose = (value: string) =>
    act(() => {
      const el = pick() as HTMLSelectElement;
      el.value = value;
      el.dispatchEvent(new Event('change', { bubbles: true }));
    });
  const [first, second] = keys() as [string, string];
  const [node] = first.split(':') as [string];
  const set = (to: number) =>
    act(() => {
      const e = beginWeightEdit({ kind: 'W', node, i: 0, j: 0 });
      e?.set(to);
      e?.commit();
    });
  const start = s().host?.[node]?.W?.[0] ?? Number.NaN;
  choose(second);
  away(() => set(start + 1));
  // the axis is the first parameter again after a remount; its values were followed all along
  expect(pick()?.value).toBe(first);
  expectPainted(start, start + 1);
  choose(second);
  expect(painted()).toBeNull();
  choose(first);
  expect(painted()).toBeNull();
});

test('a lesson leaves none of its values in the interval of the app', async () => {
  handDrag(bias() - 1);
  unmount?.();
  await act(() => openLesson('l1-dial'));
  await act(async () => closeLesson());
  swept = [];
  mount();
  expectForgotten();
});
