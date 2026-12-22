// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, expect, test } from 'vitest';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { connect, parseFile } from '@tinker/core';
import { loadEngine } from '../src/engine.js';
import meanModel from '../src/lessons/l1-mean/model.json';
import lineModel from '../src/lessons/_line/model.json';
import testModel from '../src/lessons/_test/model.json';
import { Dial, LossCurve, NumberLine } from '../src/lessons/kit/index.js';
import { arcFlattening, placeDots } from '../src/lessons/kit/numberLineLayout.js';
import { onStroke } from '../src/canvas/weightEdit.js';
import { useStore } from '../src/state/store.js';
import { loadParsed } from '../src/topbar/FileMenu.js';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
(globalThis as { ResizeObserver?: unknown }).ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};

const TIMES = [22, 25, 27, 28, 30, 31, 33, 36, 41, 47];
const s = () => useStore.getState();
const bias = () => Number(s().host?.['bias']?.b?.[0]?.toFixed(4));
let root: Root | null = null;
let host: HTMLElement;

beforeAll(async () => {
  await loadEngine();
}, 60000);

const load = (model: unknown) => {
  const parsed = parseFile(model);
  if (!parsed.ok) throw new Error(parsed.error);
  loadParsed(parsed.file);
  useStore.setState({ past: [], future: [], canUndo: false, canRedo: false });
};
beforeEach(() => {
  s().pause();
  load(lineModel);
});
afterEach(() => {
  act(() => root?.unmount());
  root = null;
  document.body.innerHTML = '';
});

async function mount(ui: ReactNode) {
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
  await act(async () => root?.render(ui));
}

const all = (id: string) => [...host.querySelectorAll(`[data-testid="${id}"]`)];
const slider = () => all('numberline-slider')[0] as HTMLElement;
const problem = () => all('kit-problem')[0]?.textContent;
const key = (type: string, k: string) =>
  act(() => void slider().dispatchEvent(new KeyboardEvent(type, { key: k, bubbles: true })));
const line = <NumberLine param="bias" min={15} max={55} step={0.1} misses />;

test('a dot and a miss per target, and the prediction', async () => {
  await mount(line);
  const values = all('numberline-dot').map((d) => Number(d.getAttribute('data-value')));
  expect(values).toEqual(TIMES);
  // Every value has a row of its own.
  expect(new Set(all('numberline-dot').map((d) => d.getAttribute('cy'))).size).toBe(10);
  const misses = all('numberline-miss').map((m) => Number(m.getAttribute('data-miss')));
  expect(misses).toEqual(TIMES.map((t) => t - 40));
  expect(all('numberline-value')[0]?.textContent).toBe('40.0');
  expect(slider().getAttribute('role')).toBe('slider');
  expect(slider().getAttribute('aria-valuenow')).toBe('40');
  expect(host.querySelector('path')).toBeNull();
});

test('misses="arcs" adds one arc per miss', async () => {
  await mount(<NumberLine param="bias" min={15} max={55} misses="arcs" />);
  expect(host.querySelectorAll('path')).toHaveLength(10);
});

test('arcs go under absolute error and come back, the lines stay', async () => {
  load(meanModel);
  await mount(<NumberLine param="bias" min={15} max={55} misses="arcs" />);
  const wire = (from: string) => act(() => void s().apply(connect(s().graph, from, 'loss')));
  expect(host.querySelectorAll('path')).toHaveLength(10);
  wire('abs');
  expect(host.querySelectorAll('path')).toHaveLength(0);
  expect(all('numberline-miss')).toHaveLength(10);
  wire('err');
  expect(host.querySelectorAll('path')).toHaveLength(10);
});

test('a LossCurve under a NumberLine needs a range', async () => {
  await mount(<LossCurve param="bias" underNumberLine />);
  expect(problem()).toContain('needs its min and max as the range');
});

test('arrow keys are one undo step and paint strokes; Home and End jump', async () => {
  await mount(line);
  const strokes: [number, number][] = [];
  const off = onStroke((_, from, to) => strokes.push([from, to]));
  key('keydown', 'ArrowLeft');
  key('keydown', 'ArrowLeft');
  key('keyup', 'ArrowLeft');
  act(() => slider().blur());
  act(() => void slider().dispatchEvent(new FocusEvent('focusout', { bubbles: true })));
  expect(bias()).toBe(39.8);
  expect(strokes).toHaveLength(2);
  expect(s().past).toHaveLength(1);
  key('keydown', 'End');
  expect(bias()).toBe(55);
  expect(strokes).toHaveLength(2);
  off();
});

test('a drag is one undo step, snapped to the step', async () => {
  await mount(line);
  const rect = { left: 0, width: 528, top: 0, height: 200 } as DOMRect; // 10 px per minute
  slider().getBoundingClientRect = () => rect;
  const pointer = (type: string, x: number) =>
    act(() => {
      const e = new MouseEvent(type, { clientX: x, bubbles: true, button: 0 });
      Object.defineProperties(e, { pointerId: { value: 1 }, pointerType: { value: 'touch' } });
      slider().dispatchEvent(e);
    });
  pointer('pointerdown', 64 + 100);
  expect(bias()).toBe(25);
  pointer('pointermove', 64 + 150);
  pointer('pointerup', 64 + 170.4);
  expect(bias()).toBe(32);
  expect(s().past).toHaveLength(1);
  act(() => s().undo());
  expect(bias()).toBe(40);
});

test('next to a Dial for the same parameter, both show the one value', async () => {
  await mount(
    <>
      <Dial param="bias" min={15} max={55} step={0.1} />
      {line}
    </>,
  );
  key('keydown', 'ArrowRight');
  expect(all('dial-value')[0]?.textContent).toBe('40.1');
  expect(all('numberline-value')[0]?.textContent).toBe('40.1');
});

test('a sentence instead of a wrong picture', async () => {
  await mount(<NumberLine param="y" min={0} max={1} />);
  expect(problem()).toContain('not a parameter');
  act(() => root?.render(<NumberLine param="bias" min={30} max={55} />));
  expect(problem()).toContain('contain every target');
  act(() => load(testModel)); // two classes
  act(() => root?.render(<NumberLine param="bias" min={0} max={1} />));
  expect(problem()).toContain('not a class');
});

test('a prediction that is not the Bias itself', async () => {
  load({
    ...lineModel,
    graph: {
      ...lineModel.graph,
      nodes: [...lineModel.graph.nodes, { id: 'two', type: 'bias' }],
      edges: [...lineModel.graph.edges, ['bias', 'two']],
      predictions: ['two'],
    },
  });
  await mount(<NumberLine param="bias" min={15} max={55} />);
  expect(problem()).toContain('prediction to be the Bias piece');
});

test('placing: rows with room, stacks without, always inside the height', () => {
  const x = (v: number) => v * 10;
  const many = Array.from({ length: 200 }, (_, i) => 22 + (i % 25));
  for (const height of [90, 400, 900]) {
    const l = placeDots(many, x, height);
    expect(l.lanes).toBe(false);
    expect(l.dots).toHaveLength(200);
    expect(Math.max(...l.dots.map((d) => d.up))).toBeLessThanOrEqual(height);
    // equal values are not on top of each other
    const same = l.dots.filter((d) => d.value === 22).map((d) => d.up);
    expect(new Set(same).size).toBe(same.length);
  }
  const few = placeDots([30, 30, 30], x, 90);
  expect(few.lanes).toBe(true);
  expect(new Set(few.dots.map((d) => d.up)).size).toBe(3);
});

test('arcs are flattened by one factor, never stretched', () => {
  expect(arcFlattening(100, 200)).toBe(1);
  expect(arcFlattening(400, 100)).toBe(0.5);
});

const withData = (y: number[], data: object = {}) =>
  load({
    ...lineModel,
    graph: { ...lineModel.graph, data: { ...lineModel.graph.data, n: y.length, ...data } },
    csv: { ...lineModel.csv, x: y.map((_, i) => [i]), y },
  });

test('ends beyond the limit of hand edits: a sentence, on a NumberLine and a Dial', async () => {
  await mount(<NumberLine param="bias" min={15} max={450} />);
  expect(problem()).toBe("A NumberLine's min and max must lie between -100 and 100.");
  act(() => root?.render(<Dial param="bias" min={-101} max={55} />));
  expect(problem()).toBe("A Dial's min and max must lie between -100 and 100.");
  act(() => root?.render(<Dial param="bias" min={-100} max={100} />));
  expect(problem()).toBeUndefined();
});

test('float32 targets on the ends of the range are inside it', async () => {
  withData([0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]);
  await mount(<NumberLine param="bias" min={0} max={0.1} />);
  expect(problem()).toBeUndefined();
  act(() => withData([0.7, 1, 1, 1, 1, 1, 1, 1, 1, 1]));
  act(() => root?.render(<NumberLine key="b" param="bias" min={0.7} max={1} />));
  expect(problem()).toBeUndefined();
});

test('tick labels are distinct on a narrow range', async () => {
  withData(Array.from({ length: 10 }, (_, i) => 50.001 + i * 0.0001));
  await mount(<NumberLine param="bias" min={50.001} max={50.002} />);
  const ticks = [...host.querySelectorAll('svg g > line + text')].map((t) => t.textContent);
  expect(ticks.length).toBeGreaterThan(1);
  expect(new Set(ticks).size).toBe(ticks.length);
});

test('the margin holds a long number beside an end dot', async () => {
  withData([15.12345, 20, 21, 22, 23, 24, 25, 26, 27, 55]);
  await mount(<NumberLine param="bias" min={15.12345} max={55} />);
  const first = all('numberline-dot')[0];
  expect(all('numberline-number')[0]?.textContent).toBe('15.12345');
  expect(Number(first?.getAttribute('cx'))).toBeGreaterThanOrEqual(10 + 8 * 7);
});

test('the spoken value has the axis label', async () => {
  await mount(<NumberLine param="bias" min={15} max={55} step={0.1} label="Time (minutes)" />);
  expect(slider().getAttribute('aria-valuetext')).toBe('40.0, Time (minutes)');
});

test('rows held out for validation are counted, only when there are any', async () => {
  await mount(line);
  expect(all('numberline-held-out')).toHaveLength(0);
  act(() => withData(TIMES, { val: 0.3 }));
  expect(all('numberline-held-out')[0]?.textContent).toBe('3 validation rows not shown');
  expect(all('numberline-dot')).toHaveLength(7);
});
