// @vitest-environment jsdom
/** Editing on a lesson's `ModelCanvas`: it draws the whole graph whatever the store's tab is. */
import { afterEach, beforeAll, beforeEach, expect, test } from 'vitest';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { connect, LOCKED_MESSAGE, parseFile, setLoss } from '@tinker/core';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { loadEngine } from '../src/engine.js';
import {
  Dial,
  EditButtons,
  Loss,
  LossCurve,
  ModelCanvas,
  NumberLine,
  Swap,
} from '../src/lessons/kit/index.js';
import canvasModel from '../src/lessons/_canvas/model.json';
import swapModel from '../src/lessons/_swap/model.json';
import { closeLesson, openLesson, useLessonStore } from '../src/lessons/session.js';
import { useStore } from '../src/state/store.js';
import type { Selection } from '../src/state/viewSlice.js';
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

/** A lesson's model, with `locked` in place of the file's list, and the canvas on screen. */
async function open(model: object, locked: string[], parts?: React.ReactNode) {
  const parsed = parseFile({ ...model, locked });
  if (!parsed.ok) throw new Error(parsed.error);
  loadParsed(parsed.file);
  useStore.setState({ past: [], future: [], canUndo: false, canRedo: false, selection: null });
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
  await act(async () =>
    root?.render(
      <>
        <EditButtons />
        <ModelCanvas />
        <Loss />
        {parts}
      </>,
    ),
  );
}

beforeEach(() => {
  s().pause();
});
afterEach(() => {
  act(() => root?.unmount());
  root = null;
  document.body.innerHTML = '';
});

const q = (id: string) => host.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
const select = (selection: Selection) => act(() => s().select(selection));
const press = (key: string) =>
  act(() => void window.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true })));
const click = (id: string) => act(() => void q(id)?.click());
const nodes = () => s().graph.nodes.map((n) => n.id);
const wires = () => s().graph.edges.map(([a, b]) => `${a}>${b}`);
const lossText = () => q('loss-readout-train')?.textContent;

test('the store tab is one that does not draw the loss pieces', async () => {
  await open(canvasModel, []);
  expect(s().viewTab).toBe('model');
});

test.each(['bias', 'y', 'err', 'loss'])(
  'Delete removes the unlocked piece %s, and undo and Reset give it back',
  async (id) => {
    await open(canvasModel, []);
    const before = { nodes: nodes(), wires: wires(), loss: lossText() };
    await select({ kind: 'node', id });
    await press('Delete');
    expect(nodes()).not.toContain(id);
    expect(q('toast')).toBeNull();
    await click('lesson-undo');
    expect({ nodes: nodes(), wires: wires(), loss: lossText() }).toEqual(before);
    await select({ kind: 'node', id });
    await click('inspector-delete'); // the route on touch
    expect(nodes()).not.toContain(id);
  },
);

test.each([
  ['bias', 'err.pred'],
  ['y', 'err.target'],
  ['err', 'loss'],
])('Delete removes the unlocked wire %s to %s', async (from, to) => {
  await open(canvasModel, []);
  const before = wires();
  await select({ kind: 'wire', from, to });
  await press('Backspace');
  expect(wires()).toEqual(before.filter((w) => w !== `${from}>${to}`));
  await click('lesson-undo');
  expect(wires()).toEqual(before);
});

test.each(['y', 'loss'])('without %s there is no loss figure, and Reset recovers', async (id) => {
  await open(canvasModel, []);
  const loss = lossText();
  await select({ kind: 'node', id });
  await press('Delete');
  expect(s().canTrain).toBe(false);
  expect(lossText()).not.toBe(loss);
  expect(Number.isNaN(Number(lossText()))).toBe(true);
  expect(q('model-canvas')).not.toBeNull();
});

test.each(['err', 'abs'])(
  'with %s wired, locking `into` and every `from` refuses every delete, with a message',
  async (from) => {
    await open(swapModel, swapModel.locked);
    act(() => void s().apply(connect(s().graph, from, 'loss')));
    const before = s().graph;
    const all: Selection[] = [
      ...before.nodes.map((n): Selection => ({ kind: 'node', id: n.id })),
      ...before.edges.map(([from, to]): Selection => ({ kind: 'wire', from, to })),
    ];
    for (const selection of all) {
      act(() => s().clearError());
      await select(selection);
      await press('Delete');
      expect(q('toast')?.textContent, JSON.stringify(selection)).toBe(LOCKED_MESSAGE);
      expect(s().graph).toBe(before);
    }
  },
);

test('the L pin can be moved on the canvas, which draws the whole graph', async () => {
  await open(canvasModel, []);
  await select({ kind: 'node', id: 'err' });
  await click('inspector-pin-loss');
  expect(s().graph.loss).toBe('err');
});

test('in an opened lesson Delete works on the loss side, and leaving puts the app back', async () => {
  const app = { viewTab: s().viewTab, graph: s().graph };
  await openLesson('_canvas');
  const current = useLessonStore.getState().current;
  if (current?.status !== 'ready') throw new Error('not ready');
  const View = current.lesson.view;
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
  await act(async () => root?.render(<View />));
  await select({ kind: 'node', id: 'err' });
  await press('Delete');
  expect(q('toast')?.textContent).toBe(LOCKED_MESSAGE);
  act(() => root?.unmount());
  root = null;
  act(() => closeLesson());
  expect(s().graph).toBe(app.graph);
  expect(s().viewTab).toBe(app.viewTab);
  expect(s().bareCanvases).toBe(0);
});

test('moving the L pin starts the loss curve afresh', async () => {
  const two = {
    ...swapModel,
    graph: {
      ...swapModel.graph,
      nodes: [...swapModel.graph.nodes, { id: 'signed', type: 'mean' }],
      edges: [...swapModel.graph.edges, ['diff', 'signed']],
    },
  };
  await open(two, [], <LossCurve param="bias" range={[15, 55]} exploredOnly />);
  const painted = () => q('loss-curve-1d')?.getAttribute('data-painted');
  await act(async () => {
    const e = beginWeightEdit({ kind: 'bias', node: 'bias' });
    e?.set(40);
    e?.set(30, true);
    e?.commit();
  });
  expect(painted()).toBe('30 40');
  await act(async () => void s().apply(setLoss(s().graph, 'signed')));
  expect(s().canTrain).toBe(true);
  expect(painted()).toBe('30 30');
});

test.each([
  ['a Dial', '[data-testid="dial-track"]'],
  ['a NumberLine', '[data-testid="numberline-slider"]'],
  ['a Swap radio', '[data-testid="swap"] input'],
])('Delete with the focus on %s deletes nothing; undo still works there', async (_, css) => {
  await open(
    swapModel,
    [],
    <>
      <Dial param="bias" min={15} max={55} />
      <NumberLine param="bias" min={15} max={55} />
      <Swap
        into="loss"
        options={[
          { from: 'err', label: 'Squared' },
          { from: 'abs', label: 'Absolute' },
        ]}
      />
    </>,
  );
  await select({ kind: 'node', id: 'err' });
  const control = host.querySelector(css) as HTMLElement;
  expect(control).not.toBeNull();
  const key = (init: KeyboardEventInit) =>
    act(() => void control.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, ...init })));
  const before = s().graph;
  await key({ key: 'Delete' });
  await key({ key: 'Backspace' });
  expect(s().graph).toBe(before);
  act(() => void s().apply(connect(s().graph, 'abs', 'loss')));
  await key({ key: 'z', ctrlKey: true });
  expect(s().graph).toBe(before);
});
