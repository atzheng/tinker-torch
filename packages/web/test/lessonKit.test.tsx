// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, expect, test } from 'vitest';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { parseFile } from '@tinker/core';
import { useEditShortcuts } from '../src/canvas/actions.js';
import { loadEngine } from '../src/engine.js';
import {
  Dial,
  Examples,
  Loss,
  LossCurve,
  ModelCanvas,
  defineLesson,
  useLoss,
  useParam,
} from '../src/lessons/kit/index.js';
import {
  cleanFloat,
  defaultStep,
  showValue,
  snapToStep,
  zeroWhereRight,
} from '../src/lessons/kit/values.js';
import { ENGINE_FAILED, LessonPage } from '../src/lessons/LessonPage.js';
import testModel from '../src/lessons/_test/model.json';
import { useLessonStore } from '../src/lessons/session.js';
import { paintedPart, stableYRange } from '../src/plot/lossCurve1d.js';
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
  const parsed = parseFile(testModel);
  if (!parsed.ok) throw new Error(parsed.error);
  loadParsed(parsed.file);
  useStore.setState({ past: [], future: [], canUndo: false, canRedo: false });
  s().freshRun();
});
afterEach(() => unmount());

function unmount() {
  act(() => root?.unmount());
  root = null;
  document.body.innerHTML = '';
}

function Keys() {
  useEditShortcuts();
  return null;
}

/** Mounts outside the app grid: only the parts and the page's shortcuts. */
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

const Parts = () => (
  <>
    <Dial param="bias" min={0} max={1} />
    <Loss />
    <LossCurve param="bias" range={[0, 1]} exploredOnly />
    <Examples />
  </>
);

const q = (id: string) => host.querySelector(`[data-testid="${id}"]`) as HTMLElement;
const shown = () => q('dial-value').textContent;
const loss = () => q('loss-readout').textContent ?? '';
const painted = () => q('loss-curve-1d').getAttribute('data-painted');
const bias = () => cleanFloat(s().host?.bias?.b?.[0] as number);
const cells = () =>
  [...host.querySelectorAll('[data-testid="example-cell"]')].map((c) => c.textContent);

/** jsdom has no PointerEvent and no layout: the rail is 100 px wide, so x is the value in %. */
function pointer(type: string, x: number, pointerId = 1) {
  const track = q('dial-track');
  const rail = track.firstElementChild as HTMLElement;
  rail.getBoundingClientRect = () => ({ left: 0, width: 100 }) as DOMRect;
  const e = new MouseEvent(type, { bubbles: true, cancelable: true, clientX: x, button: 0 });
  Object.assign(e, { pointerId, pointerType: 'mouse' });
  act(() => void track.dispatchEvent(e));
}
const drag = (from: number, to: number) => {
  pointer('pointerdown', from);
  pointer('pointermove', (from + to) / 2);
  pointer('pointermove', to);
  pointer('pointerup', to);
};
function key(type: 'keydown' | 'keyup', k: string, more: KeyboardEventInit = {}) {
  act(
    () =>
      void q('dial-track').dispatchEvent(
        new KeyboardEvent(type, { key: k, bubbles: true, ...more }),
      ),
  );
}
const press = (k: string) => {
  key('keydown', k);
  key('keyup', k);
};
const wait = (ms: number) => act(() => new Promise<void>((r) => setTimeout(r, ms)));
const undo = () => act(() => s().undo());
const redo = () => act(() => s().redo());

test('every part renders outside the app, with no show.ui or with one that hides everything', async () => {
  for (const show of [null, { ui: [] as string[] }]) {
    useStore.setState({ show });
    await mount(<Parts />);
    expect(shown()).toBe('0.50');
    expect(loss()).toContain('0.6931');
    expect(cells()).toHaveLength(10);
    expect(q('loss-curve-1d').getAttribute('data-x')).toBe('0 1');
    expect(painted()).toBe('');
    unmount();
  }
});

test('a drag updates every part and is one undo step', async () => {
  await mount(<Parts />);
  const y = q('loss-curve-1d').getAttribute('data-y');
  pointer('pointerdown', 20);
  expect(shown()).toBe('0.20');
  expect(loss()).toContain('0.639');
  expect(s().past).toHaveLength(0);
  pointer('pointermove', 25);
  pointer('pointermove', 30);
  pointer('pointerup', 30);
  expect(shown()).toBe('0.30');
  expect(bias()).toBe(0.3);
  expect(loss()).toContain('0.6109');
  expect(cells().filter((c) => c === '0.30')).toHaveLength(3);
  expect(cells().filter((c) => c === '0.70')).toHaveLength(7);
  expect(s().past).toHaveLength(1);
  // the visited interval survives the commit, and the y axis has not moved
  expect(painted()?.split(' ').map(Number).map(cleanFloat)).toEqual([0.2, 0.5]);
  expect(q('loss-curve-1d').getAttribute('data-y')).toBe(y);
  undo();
  expect(shown()).toBe('0.50');
  expect(loss()).toContain('0.6931');
  redo();
  expect(shown()).toBe('0.30');
});

test('a tap sets the value as one step', async () => {
  await mount(<Parts />);
  pointer('pointerdown', 70);
  pointer('pointerup', 70);
  expect(shown()).toBe('0.70');
  expect(s().past).toHaveLength(1);
});

test('a cancelled or unmounted drag puts the value back and leaves no edit open', async () => {
  await mount(<Parts />);
  pointer('pointerdown', 20);
  pointer('pointercancel', 20);
  expect(bias()).toBe(0.5);
  expect(s().past).toHaveLength(0);
  pointer('pointerdown', 80);
  unmount();
  expect(bias()).toBe(0.5);
  expect(s().past).toHaveLength(0);
});

test('another lesson taking the store ends a drag before the model changes', async () => {
  await mount(<Parts />);
  pointer('pointerdown', 20);
  act(() => useLessonStore.setState({ current: { slug: 'x', key: 1, status: 'loading' } }));
  expect(bias()).toBe(0.5);
  act(() => useLessonStore.setState({ current: null }));
});

test('undo during a drag keeps the drag as a step that redo brings back', async () => {
  await mount(<Parts />);
  drag(50, 40);
  pointer('pointerdown', 40);
  pointer('pointermove', 10);
  await wait(30);
  key('keydown', 'z', { ctrlKey: true });
  expect(shown()).toBe('0.40');
  pointer('pointermove', 90);
  pointer('pointerup', 90);
  expect(shown()).toBe('0.40');
  redo();
  expect(shown()).toBe('0.10');
});

test('arrow keys step, and a burst is one undo step', async () => {
  await mount(<Parts />);
  for (let i = 0; i < 10; i++) press('ArrowLeft');
  for (let i = 0; i < 5; i++) key('keydown', 'ArrowLeft'); // held
  key('keyup', 'ArrowLeft');
  press('PageDown');
  press('PageUp');
  press('ArrowLeft');
  press('ArrowLeft');
  press('ArrowLeft');
  press('ArrowRight');
  press('ArrowLeft');
  press('ArrowLeft');
  expect(shown()).toBe('0.31');
  press('ArrowLeft');
  expect(shown()).toBe('0.30');
  expect(bias()).toBe(0.3);
  expect(s().past).toHaveLength(0);
  await wait(700);
  expect(s().past).toHaveLength(1);
  undo();
  expect(shown()).toBe('0.50');
  press('End');
  expect(shown()).toBe('1.00');
  press('Home');
  expect(shown()).toBe('0.00');
});

test('Ctrl+Z with the dial focused undoes the keys just pressed', async () => {
  await mount(<Parts />);
  press('ArrowRight');
  press('ArrowRight');
  key('keydown', 'z', { metaKey: true });
  expect(shown()).toBe('0.50');
  redo();
  expect(shown()).toBe('0.52');
});

test('at 0 and 1 the loss is infinite, nothing shows NaN, and moving back recovers', async () => {
  await mount(<Parts />);
  for (const end of [0, 100]) {
    drag(50, end);
    expect(shown()).toBe(end === 0 ? '0.00' : '1.00');
    expect(loss()).toContain('∞');
    expect(host.textContent).not.toContain('NaN');
    expect(cells().filter((c) => c === '1.00')).toHaveLength(end === 0 ? 7 : 3);
    expect(cells().filter((c) => c === '0')).toHaveLength(end === 0 ? 3 : 7);
    expect(s().diverged).toBe(false);
    drag(end, 30);
    expect(loss()).toContain('0.6109');
  }
  undo();
  expect(shown()).toBe('1.00');
  undo();
  expect(shown()).toBe('0.30');
});

test('a value outside the dial is shown as it is', async () => {
  function Set() {
    const { value, set } = useParam('bias');
    const l = useLoss();
    return (
      <button type="button" data-testid="set" onClick={() => set(2)}>
        {value} {String(l)}
      </button>
    );
  }
  await mount(
    <>
      <Parts />
      <Set />
    </>,
  );
  act(() => q('set').click());
  expect(shown()).toBe('2.00');
  expect(q('dial-track').getAttribute('aria-valuenow')).toBe('1');
  expect(q('loss-readout-prob').textContent).toContain('the prediction reached 2');
  expect(host.textContent).not.toContain('NaN');
  press('ArrowRight');
  expect(shown()).toBe('1.00');
});

test('loss modes are chosen by props, not by the store', async () => {
  useStore.setState({ lossMode: 'likelihood' });
  await mount(
    <>
      <Loss />
      <Loss mode="total" title="Total" />
      <Loss mode="likelihood" />
    </>,
  );
  const [mean, total, lik] = [...host.querySelectorAll('[data-testid="loss-readout-train"]')];
  expect(mean?.textContent).toBe('0.6931');
  expect(total?.textContent).toBe('6.931');
  expect(Number(lik?.textContent)).toBeCloseTo(0.5 ** 10, 5);
});

test('a wrong param id is one sentence, not a crash', async () => {
  await mount(
    <>
      <Dial param="nope" min={0} max={1} />
      <LossCurve param="loss" />
      <Dial param="bias" min={1} max={0} />
    </>,
  );
  expect(
    [...host.querySelectorAll('[data-testid="kit-problem"]')].map((p) => p.textContent),
  ).toEqual([
    'There is no piece "nope" in this lesson\'s model.',
    'The piece "loss" is not a parameter: give the id of a Weight or Bias piece.',
    'A Dial needs min below max and a positive step.',
  ]);
});

test('ModelCanvas draws the graph without the canvas buttons', async () => {
  await mount(<ModelCanvas />);
  expect(q('canvas-svg')).not.toBeNull();
  for (const id of ['grain-toggle', 'fit-view', 'canvas-hints']) expect(q(id)).toBeNull();
});

test('a lesson page says once that the training engine failed', async () => {
  useStore.setState({ engineStatus: 'error' });
  const lesson = defineLesson({ slug: 'x', title: 'x', model: testModel, view: Parts });
  useLessonStore.setState({ current: { slug: 'x', key: 1, status: 'ready', lesson } });
  await mount(<LessonPage slug="x" notice="small" />);
  expect(host.querySelectorAll('[data-testid="lesson-engine"]')).toHaveLength(1);
  expect(q('lesson-engine').textContent).toBe(ENGINE_FAILED);
  useStore.setState({ engineStatus: 'ready' });
  useLessonStore.setState({ current: null });
});

test('dial numbers have no float noise', () => {
  expect(snapToStep(0.1 + 0.2, 0, 1, 0.1)).toBe(0.3);
  expect(snapToStep(30 / 100, 0, 1, 0.01)).toBe(0.3);
  expect(snapToStep(9, 0, 1, 0.3)).toBe(1);
  expect(cleanFloat(Math.fround(0.3))).toBe(0.3);
  expect(defaultStep(0, 1)).toBe(0.01);
  expect(defaultStep(-3, 3)).toBe(0.1);
  expect(showValue(Math.fround(0.3), 0.01)).toBe('0.30');
  expect(showValue(0.31415, 0.01)).toBe('0.3141');
});

test('only an example predicted right with certainty has its NaN replaced', () => {
  const out = zeroWhereRight(Float32Array.of(NaN, Infinity, NaN), [0, 1, 1], [0]);
  expect(Array.from(out)).toEqual([0, Infinity, NaN]);
});

test('the stable y range ignores non-finite ends; the painted part is the visited one', () => {
  const y = stableYRange(Float32Array.of(NaN, 2, 0.7, 0.6, 0.8, 1, 30, Infinity));
  expect(y.lo).toBeLessThan(0.6);
  expect(y.hi).toBeLessThan(4);
  const grid = Float32Array.of(0, 0.25, 0.5, 0.75, 1);
  const p = paintedPart(grid, grid, [0.3, 0.8], [3, 8]);
  expect(Array.from(p.values).map(cleanFloat)).toEqual([0.3, 0.5, 0.75, 0.8]);
  expect(Array.from(p.curve)).toEqual([3, 0.5, 0.75, 8]);
});
