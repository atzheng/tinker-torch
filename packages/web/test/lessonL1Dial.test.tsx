// @vitest-environment jsdom
import { afterAll, beforeAll, expect, test } from 'vitest';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { loadEngine } from '../src/engine.js';
import { LessonPage } from '../src/lessons/LessonPage.js';
import lesson from '../src/lessons/l1-dial/index.js';
import { closeLesson, openLesson } from '../src/lessons/session.js';
import { useStore } from '../src/state/store.js';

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

let root: Root;
const host = document.body.appendChild(document.createElement('div'));
const all = (id: string) => [...host.querySelectorAll(`[data-testid="${id}"]`)];
const one = (id: string) => all(id)[0] as HTMLElement;

beforeAll(async () => {
  await loadEngine();
  await openLesson('l1-dial');
  root = createRoot(host);
  await act(async () => root.render(<LessonPage slug="l1-dial" notice="small" />));
}, 60000);
afterAll(() => {
  act(() => root.unmount());
  closeLesson();
});

test('ten deliveries, late on 2, 5 and 9', () => {
  const { dataset } = useStore.getState();
  expect(dataset.info.classNames).toEqual(['on time', 'late']);
  expect([...dataset.yTrain]).toEqual([0, 1, 0, 0, 1, 0, 0, 0, 1, 0]);
  expect(all('example-cell')).toHaveLength(10);
});

test('the page has the dial, the loss, the curve and the deliveries, and nothing else', () => {
  for (const id of ['dial', 'loss-readout', 'loss-curve-1d', 'example-strip']) {
    expect(all(id), id).toHaveLength(1);
  }
  expect(one('loss-readout-title').textContent).toBe('Training loss');
  // The only control is the dial: no palette, training bar or graph.
  expect(host.querySelectorAll('button, select, input, svg.tk-canvas')).toHaveLength(0);
  expect(all('dial-track')).toHaveLength(1);
});

test('the loss is 0.6931 at 0.50 and smallest, 0.6109, at the declared answer 0.30', () => {
  const { answer } = lesson;
  if (!answer || !('param' in answer)) throw new Error('no answer');
  expect(answer.value).toBe(0.3);
  const shown = () => one('loss-readout-train').textContent;
  expect(one('dial-value').textContent).toBe('0.50');
  expect(shown()).toBe('0.6931');

  // Walk the dial's whole grid with the keyboard, reading the page at every value.
  const track = one('dial-track');
  const press = (key: string) =>
    act(() => {
      for (const type of ['keydown', 'keyup']) {
        track.dispatchEvent(new KeyboardEvent(type, { key, bubbles: true }));
      }
    });
  press('Home');
  const losses = new Map<string, number>();
  for (let i = 0; i <= 100; i++) {
    const text = shown() ?? '';
    losses.set(one('dial-value').textContent ?? '', text === '∞' ? Infinity : Number(text));
    press('ArrowRight');
  }
  expect(losses.size).toBe(101);
  const min = Math.min(...losses.values());
  expect(min).toBe(0.6109);
  expect([...losses].filter(([, l]) => l === min).map(([v]) => v)).toEqual(['0.30']);
  expect(losses.get('0.29')).toBe(0.6111);
  expect(losses.get('0.31')).toBe(0.6111);
});
