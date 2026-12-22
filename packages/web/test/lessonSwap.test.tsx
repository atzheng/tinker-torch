// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, expect, test } from 'vitest';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { connect, parseFile } from '@tinker/core';
import { useEditShortcuts } from '../src/canvas/actions.js';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { loadEngine } from '../src/engine.js';
import { Dial, Examples, Loss, LossCurve, Swap } from '../src/lessons/kit/index.js';
import { cleanFloat } from '../src/lessons/kit/values.js';
import swapModel from '../src/lessons/_swap/model.json';
import { lockedIds } from '../src/state/locks.js';
import { useStore } from '../src/state/store.js';
import { loadParsed } from '../src/topbar/FileMenu.js';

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
let root: Root | null = null;
let host: HTMLElement;

beforeAll(async () => {
  await loadEngine();
}, 60000);

beforeEach(() => {
  s().pause();
  const parsed = parseFile(swapModel);
  if (!parsed.ok) throw new Error(parsed.error);
  loadParsed(parsed.file);
  useStore.setState({ past: [], future: [], canUndo: false, canRedo: false });
});
afterEach(() => {
  act(() => root?.unmount());
  root = null;
  document.body.innerHTML = '';
});

function Keys() {
  useEditShortcuts();
  return null;
}

async function mount(ui: ReactNode) {
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
  await act(async () =>
    root?.render(
      <>
        <Keys />
        {ui}
      </>,
    ),
  );
}

const SQUARED = { from: 'err', label: 'Squared' };
const OPTIONS = [SQUARED, { from: 'abs', label: 'Absolute $|e|$' }];
const Parts = () => (
  <>
    <Dial param="bias" min={15} max={55} step={0.1} />
    <Swap into="loss" options={OPTIONS} title="Loss" />
    <Loss />
    <LossCurve param="bias" range={[15, 55]} exploredOnly />
    <Examples />
  </>
);

const q = (id: string) => host.querySelector(`[data-testid="${id}"]`) as HTMLElement;
const radios = () => [...host.querySelectorAll<HTMLInputElement>('input[type="radio"]')];
const chosen = () => radios().find((r) => r.checked)?.value;
const choose = (i: number) => act(() => void radios()[i]?.click());
const bias = () => cleanFloat(s().host?.bias?.b?.[0] as number);
const loss = () => s().liveLoss?.train as number;
const setBias = (v: number) =>
  act(() => {
    const e = beginWeightEdit({ kind: 'bias', node: 'bias' });
    e?.set(v);
    e?.commit();
  });
const painted = () => q('loss-curve-1d').getAttribute('data-painted');
const top = () => Number((q('loss-curve-1d').getAttribute('data-y') ?? '').split(' ')[1]);
const undo = () => act(() => s().undo());
const redo = () => act(() => s().redo());

test('swapping the loss and back gives the right losses and keeps the parameter', async () => {
  await mount(<Parts />);
  await setBias(32);
  expect(chosen()).toBe('err');
  expect(loss()).toBeCloseTo(51.8, 3);
  // Every piece is locked: the student's own gesture cannot do what the control does.
  expect(connect(s().graph, 'abs', 'loss', { locked: lockedIds() }).ok).toBe(false);
  await choose(1);
  expect(chosen()).toBe('abs');
  expect(bias()).toBe(32);
  expect(loss()).toBeCloseTo(5.8, 3);
  await setBias(30.5);
  expect(loss()).toBeCloseTo(5.6, 3);
  await choose(0);
  expect(chosen()).toBe('err');
  expect(bias()).toBe(30.5);
  expect(loss()).toBeCloseTo(54.05, 3);
  expect(q('loss-readout').textContent).toContain('54.0');
});

test('one undo step each way, and the control follows undo and redo', async () => {
  await mount(<Parts />);
  await setBias(32);
  const before = s().past.length;
  await choose(1);
  expect(s().past.length).toBe(before + 1);
  await choose(1); // already chosen: nothing
  expect(s().past.length).toBe(before + 1);
  await undo();
  expect(chosen()).toBe('err');
  expect(loss()).toBeCloseTo(51.8, 3);
  await redo();
  expect(chosen()).toBe('abs');
  expect(loss()).toBeCloseTo(5.8, 3);
  await undo();
  await undo(); // the value set by hand, across the swap
  expect(bias()).toBe(40);
  await redo();
  await redo();
  expect(bias()).toBe(32);
  expect(chosen()).toBe('abs');
});

test('Ctrl+Z works with a radio focused', async () => {
  await mount(<Parts />);
  await choose(1);
  await act(
    async () =>
      void radios()[1]?.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, bubbles: true }),
      ),
  );
  expect(chosen()).toBe('err');
});

test('a drag or a canvas edit still open is kept first, as its own step', async () => {
  await mount(<Parts />);
  const track = q('dial-track');
  (track.firstElementChild as HTMLElement).getBoundingClientRect = () =>
    ({ left: 0, width: 400 }) as DOMRect;
  const down = new MouseEvent('pointerdown', { bubbles: true, clientX: 170, button: 0 });
  Object.assign(down, { pointerId: 1, pointerType: 'mouse' });
  await act(async () => void track.dispatchEvent(down));
  await choose(1);
  expect(bias()).toBe(32);
  expect(loss()).toBeCloseTo(5.8, 3);
  expect(s().past.length).toBe(2);
  await undo();
  expect([chosen(), bias()]).toEqual(['err', 32]);
  await undo();
  expect(bias()).toBe(40);

  const edit = beginWeightEdit({ kind: 'bias', node: 'bias' });
  await act(async () => void edit?.set(31));
  await choose(1);
  expect([chosen(), bias()]).toEqual(['abs', 31]);
  await undo();
  expect([chosen(), bias()]).toEqual(['err', 31]);
});

test('the loss curve starts afresh with an axis that fits the new loss', async () => {
  await mount(<Parts />);
  await act(async () => {
    const e = beginWeightEdit({ kind: 'bias', node: 'bias' });
    e?.set(40);
    e?.set(30, true);
    e?.commit();
  });
  expect(painted()).toBe('30 40');
  const squared = top();
  await choose(1);
  expect(painted()).toBe('30 30');
  expect(top()).toBeLessThan(squared / 5);
  await undo();
  expect(painted()).toBe('30 30');
  expect(top()).toBe(squared);
});

test('the choice is read from the model; with neither wired, none is selected', async () => {
  await mount(<Parts />);
  const at = s().graph.edges.findIndex(([, to]) => to === 'loss');
  await act(async () => {
    const graph = s().graph;
    s().apply({ ok: true, graph: { ...graph, edges: graph.edges.filter((_, i) => i !== at) } });
  });
  expect(chosen()).toBeUndefined();
  expect(radios()).toHaveLength(2);
  await choose(1);
  expect(chosen()).toBe('abs');
  await undo();
  expect(chosen()).toBeUndefined();
});

test('it is a fieldset with a legend and labelled radios of one group', async () => {
  await mount(<Parts />);
  expect(host.querySelector('fieldset legend')?.textContent).toBe('Loss');
  expect(new Set(radios().map((r) => r.name)).size).toBe(1);
  expect(radios()[1]?.closest('label')?.querySelector('.katex')).not.toBeNull();
});

const sentence = async (ui: ReactNode) => {
  await mount(ui);
  const found = host.querySelectorAll('[data-testid="kit-problem"]');
  expect(found).toHaveLength(1);
  return found[0]?.textContent;
};

test.each([
  ['nothing', OPTIONS, 'There is no piece "nothing" in this lesson\'s model.'],
  ['loss', [SQUARED, { from: 'x', label: 'x' }], 'There is no piece "x"'],
  ['loss', [SQUARED], 'A Swap needs at least two options.'],
  ['loss', [SQUARED, SQUARED], 'its own piece'],
  ['loss', [SQUARED, { from: 'y', label: 'y' }], 'A Swap cannot wire "y" into "loss"'],
  ['diff', OPTIONS, 'A Swap cannot wire'],
])('into %s, a wrong option is one sentence', async (into, options, text) => {
  expect(await sentence(<Swap into={into} options={options} />)).toContain(text);
});
