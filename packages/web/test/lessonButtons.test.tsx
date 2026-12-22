// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, expect, test } from 'vitest';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { connect, deleteEdge } from '@tinker/core';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { loadEngine } from '../src/engine.js';
import { Dial, EditButtons } from '../src/lessons/kit/index.js';
import { cleanFloat } from '../src/lessons/kit/values.js';
import { closeLesson, openLesson } from '../src/lessons/session.js';
import { useStore } from '../src/state/store.js';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const s = () => useStore.getState();
const bias = () => cleanFloat(s().host?.['bias']?.b?.[0] as number);
let root: Root | null = null;
let page: HTMLElement;

beforeAll(async () => {
  await loadEngine();
}, 60000);

beforeEach(async () => {
  await act(() => openLesson('_swap'));
});
afterEach(() => {
  act(() => root?.unmount());
  root = null;
  document.body.innerHTML = '';
  act(() => closeLesson());
});

async function mount(ui: ReactNode = <EditButtons />) {
  page = document.body.appendChild(document.createElement('div'));
  root = createRoot(page);
  await act(async () => root?.render(ui));
}

const button = (name: 'undo' | 'redo' | 'reset') =>
  page.querySelector(`[data-testid="lesson-${name}"]`) as HTMLButtonElement;
const off = () =>
  (['undo', 'redo', 'reset'] as const).map(
    (n) => button(n).getAttribute('aria-disabled') === 'true',
  );
const press = (name: 'undo' | 'redo' | 'reset') => act(() => button(name).click());
const setBias = (v: number) =>
  act(() => {
    const edit = beginWeightEdit({ kind: 'bias', node: 'bias' });
    edit?.set(v);
    edit?.commit();
  });
const wires = () => s().graph.edges.map((e) => e.join('>'));

test('nothing to do as the lesson opens, and a press does nothing', async () => {
  await mount();
  expect(off()).toEqual([true, true, true]);
  const { graph } = s();
  await press('undo');
  await press('redo');
  await press('reset');
  expect(s().graph).toBe(graph);
  expect(bias()).toBe(40);
});

test('undo and redo walk the lesson history and stop at its opening', async () => {
  await mount();
  await setBias(30);
  expect(off()).toEqual([false, true, false]);
  await press('undo');
  expect(bias()).toBe(40);
  expect(off()).toEqual([true, false, true]);
  await press('undo');
  expect(bias()).toBe(40);
  await press('redo');
  expect(bias()).toBe(30);
});

test('reset restores graph and start values as one step that undo takes back', async () => {
  await mount();
  const opened = wires();
  await setBias(30);
  act(() => void s().apply(connect(s().graph, 'abs', 'loss')));
  act(() => void s().apply(deleteEdge(s().graph, 0)));
  const changed = wires();

  await press('reset');
  expect(wires()).toEqual(opened);
  expect(bias()).toBe(40);
  expect(off()).toEqual([false, true, true]);

  await press('undo');
  expect(wires()).toEqual(changed);
  // The steps from before the reset still undo. The broken model shows no weights; mended, it
  // has the student's.
  await press('undo');
  expect(bias()).toBe(30);
  await press('undo');
  await press('undo');
  expect(bias()).toBe(40);
  expect(wires()).toEqual(opened);
  expect(off()).toEqual([true, false, true]);

  for (let i = 0; i < 4; i++) await press('redo');
  expect(wires()).toEqual(opened);
  expect(bias()).toBe(40);
});

test('reset is offered when only the weights differ, and twice in a row is one step', async () => {
  await mount();
  await setBias(20);
  await press('reset');
  const steps = s().past.length;
  await press('reset');
  expect(s().past.length).toBe(steps);
  expect(bias()).toBe(40);
  await press('undo');
  expect(bias()).toBe(20);
});

test('keys still open on a dial are kept as their own step before the button acts', async () => {
  await mount(
    <>
      <Dial param="bias" min={15} max={55} step={1} />
      <EditButtons />
    </>,
  );
  const track = page.querySelector('[role="slider"]') as HTMLElement;
  const key = (type: string) =>
    act(
      () => void track.dispatchEvent(new KeyboardEvent(type, { key: 'ArrowRight', bubbles: true })),
    );
  await key('keydown');
  await key('keyup');
  // Open: no step yet, but Undo and Reset already apply.
  expect(s().past.length).toBe(0);
  expect(off()).toEqual([false, true, false]);
  await press('reset');
  expect(bias()).toBe(40);
  await press('undo');
  expect(bias()).toBe(41);
  await press('undo');
  expect(bias()).toBe(40);
});

test('a canvas drag still open is ended before undo takes it back', async () => {
  await mount();
  act(() => beginWeightEdit({ kind: 'bias', node: 'bias' })?.set(25));
  await press('undo');
  expect(bias()).toBe(40);
  await press('redo');
  expect(bias()).toBe(25);
});

test('buttons can be left out, and a disabled one keeps focus', async () => {
  await mount(<EditButtons redo={false} />);
  expect(button('redo')).toBeNull();
  await setBias(30);
  button('undo').focus();
  await press('undo');
  expect(document.activeElement).toBe(button('undo'));
  expect(button('undo').disabled).toBe(false);
});

test('history from before the visit is out of reach', async () => {
  act(() => closeLesson());
  act(() => void s().apply(deleteEdge(s().graph, 0)));
  expect(s().canUndo).toBe(true);
  await act(() => openLesson('_swap'));
  await mount();
  expect(off()).toEqual([true, true, true]);
});
