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
import { addPiece, paintPieces, stableYRange, type Pieces } from '../src/plot/lossCurve1d.js';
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
/** The painted pieces of the curve, low to high; a lone visited value has equal ends. */
const painted = () =>
  (q('loss-curve-1d').getAttribute('data-painted') ?? '')
    .split(',')
    .filter(Boolean)
    .map((p) => p.split(' ').map((v) => cleanFloat(Number(v))));
const bias = () => cleanFloat(s().host?.bias?.b?.[0] as number);
const cells = () =>
  [...host.querySelectorAll('[data-testid="example-cell"]')].map((c) =>
    c.textContent?.replace(/[○●]/g, ''),
  );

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
    expect(painted()).toEqual([[0.5, 0.5]]);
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
  // what was dragged over survives the commit; the start is its own point; the y axis has not moved
  expect(painted()).toEqual([
    [0.2, 0.3],
    [0.5, 0.5],
  ]);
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

/** A second dial on the same page; `n` picks it. */
function pointerOn(n: number, type: string, x: number, pointerId: number) {
  const track = host.querySelectorAll<HTMLElement>('[data-testid="dial-track"]')[n] as HTMLElement;
  const rail = track.firstElementChild as HTMLElement;
  rail.getBoundingClientRect = () => ({ left: 0, width: 100 }) as DOMRect;
  const e = new MouseEvent(type, { bubbles: true, cancelable: true, clientX: x, button: 0 });
  Object.assign(e, { pointerId, pointerType: 'touch' });
  act(() => void track.dispatchEvent(e));
}
const TwoDials = () => (
  <>
    <Dial param="bias" min={0} max={1} />
    <Dial param="bias" min={0} max={1} />
  </>
);

test('keys on one dial then a drag on another: both edits land, one step each', async () => {
  await mount(<TwoDials />);
  press('ArrowRight');
  pointerOn(1, 'pointerdown', 20, 2);
  pointerOn(1, 'pointermove', 30, 2);
  pointerOn(1, 'pointerup', 30, 2);
  expect(bias()).toBe(0.3);
  expect(s().past).toHaveLength(2);
  undo();
  expect(bias()).toBe(0.51);
});

test('a second finger on another dial commits the first drag and takes over', async () => {
  await mount(<TwoDials />);
  pointerOn(0, 'pointerdown', 20, 1);
  pointerOn(1, 'pointerdown', 70, 2);
  expect(s().past).toHaveLength(1);
  pointerOn(0, 'pointermove', 10, 1); // the first finger no longer does anything
  pointerOn(1, 'pointermove', 80, 2);
  pointerOn(1, 'pointerup', 80, 2);
  pointerOn(0, 'pointerup', 10, 1);
  expect(bias()).toBe(0.8);
  expect(s().past).toHaveLength(2);
});

test('the examples say which class each one is, without colour', async () => {
  await mount(<Examples />);
  expect(q('example-key').textContent).toBe('○on time●late');
  const marks = [...host.querySelectorAll('[data-testid="example-mark"]')].map(
    (m) => m.textContent,
  );
  const late = s().dataset.yTrain;
  expect(marks).toEqual(Array.from(late, (y) => (y === 1 ? '●' : '○')));
  expect(marks.filter((m) => m === '●')).toHaveLength(3);
});

test('arrow keys visit the same values up and down, also when max is off the grid', async () => {
  await mount(<Dial param="bias" min={0} max={1} step={0.3} />);
  press('Home');
  const up = [shown()];
  for (let i = 0; i < 4; i++) {
    press('ArrowRight');
    up.push(shown());
  }
  const down = [shown()];
  for (let i = 0; i < 4; i++) {
    press('ArrowLeft');
    down.push(shown());
  }
  expect(up).toEqual(['0.0', '0.3', '0.6', '0.9', '1.0']);
  expect(down).toEqual([...up].reverse());
  drag(0, 97);
  expect(shown()).toBe('1.0');
});

test('a step with endless decimals shows a short value', async () => {
  await mount(<Dial param="bias" min={0} max={1} step={1 / 3} />);
  drag(50, 33);
  expect(shown()).toBe('0.3333');
  expect(q('dial-track').getAttribute('aria-valuetext')).toBe('0.3333');
  expect(q('dial-track').getAttribute('aria-valuenow')).toBe('0.3333');
});

test('the kit loss has no split label', async () => {
  await mount(<Loss title="Training loss" />);
  expect(loss()).toBe('Training loss0.6931');
});

test('explored only paints what was passed through, not the span between jumps', async () => {
  await mount(<Parts />);
  const tap = (x: number) => {
    pointer('pointerdown', x);
    pointer('pointerup', x);
  };
  tap(0);
  tap(100);
  expect(painted()).toEqual([
    [0, 0],
    [0.5, 0.5],
    [1, 1],
  ]);
  // a fast drag: one move far away paints all of the way
  pointer('pointerdown', 10);
  pointer('pointermove', 40);
  await wait(30);
  pointer('pointerup', 40);
  expect(painted()).toEqual([
    [0, 0],
    [0.1, 0.4],
    [0.5, 0.5],
    [1, 1],
  ]);
  tap(70);
  press('ArrowRight');
  press('ArrowRight');
  press('PageUp');
  press('End');
  press('Home');
  expect(painted()).toEqual([
    [0, 0],
    [0.1, 0.4],
    [0.5, 0.5],
    [0.7, 0.72],
    [0.82, 0.82],
    [1, 1],
  ]);
});

test('a jump by undo or useParam starts a new piece; the next step joins only its own', async () => {
  await mount(<Parts />);
  drag(30, 20);
  undo(); // back to 0.5
  press('ArrowLeft');
  expect(painted()).toEqual([
    [0.2, 0.3],
    [0.49, 0.5],
  ]);
});

test('the y axis starts at 0, so its ends say nothing about the minimum', async () => {
  await mount(<LossCurve param="bias" range={[0, 1]} exploredOnly title="Where is it lowest?" />);
  const [lo] = (q('loss-curve-1d').getAttribute('data-y') ?? '').split(' ').map(Number);
  expect(lo).toBe(0);
  expect(q('loss-curve-1d').textContent).toContain('Where is it lowest?');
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

test('the stable y range starts at 0 and cuts a steep tail; pieces join what they touch', () => {
  const y = stableYRange(Float32Array.of(NaN, 2, 0.7, 0.6, 0.8, 1, 30, Infinity));
  expect(y).toEqual({ lo: 0, hi: 2 });
  let pieces: Pieces = addPiece([], 0.3, 0.3);
  pieces = addPiece(pieces, 0.9, 0.8);
  pieces = addPiece(pieces, 0.3, 0.4);
  expect(pieces).toEqual([
    [0.3, 0.4],
    [0.8, 0.9],
  ]);
  expect(addPiece(pieces, 0.85, 0.35)).toEqual([[0.3, 0.9]]);
  const grid = Float32Array.of(0, 0.25, 0.5, 0.75, 1);
  const p = paintPieces(
    grid,
    grid,
    [
      [0.3, 0.8],
      [0.9, 0.9],
    ],
    Float32Array.of(3, 8, 9, 9),
  );
  expect(Array.from(p.values).map(cleanFloat)).toEqual([0.3, 0.5, 0.75, 0.8, 0.8, 0.9, 0.9, 0.9]);
  expect(Array.from(p.curve)).toEqual([3, 0.5, 0.75, 8, NaN, 9, 9, NaN]);
  expect(p.dots).toEqual([[0.9, 9]]);
});
