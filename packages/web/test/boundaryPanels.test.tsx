// @vitest-environment jsdom
// tinker-7it: a hand-set probability of exactly 0 or 1 in the app's own panels.
import { beforeAll, beforeEach, expect, test } from 'vitest';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { loadEngine } from '../src/engine.js';
import { beginWeightEdit } from '../src/canvas/weightEdit.js';
import { ResultsPanels } from '../src/results/ResultsPanels.js';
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
beforeEach(() => {
  s().pause();
  document.body.innerHTML = '';
});

async function mount() {
  loadBundled('lecture1-stage0');
  act(() => s().setViewTab('loss'));
  const host = document.body.appendChild(document.createElement('div'));
  const root = createRoot(host);
  await act(async () => root.render(<ResultsPanels />));
  const text = (id: string) => host.querySelector(`[data-testid="${id}"]`)?.textContent;
  const cells = () =>
    [...host.querySelectorAll('[data-testid="example-cell"]')].map((c) => c.textContent);
  return { host, text, cells, done: () => act(() => root.unmount()) };
}

async function setBias(v: number) {
  await act(async () => {
    const e = beginWeightEdit({ kind: 'bias', node: 'bias' });
    e?.set(v);
    e?.commit();
  });
}

test('at a probability of 0 or 1 the panels show infinity and 0, and recover', async () => {
  const m = await mount();
  for (const p of [0, 1]) {
    await setBias(p);
    for (const [mode, want] of [
      ['likelihood', '0'],
      ['total', '∞'],
      ['mean', '∞'],
    ] as const) {
      act(() => s().setLossMode(mode));
      expect(m.text('loss-readout-train'), `${p} ${mode}`).toBe(want);
      expect(m.text('loss-readout-prob')).toBeUndefined();
    }
    // 10 of the 30 deliveries are late
    expect(m.cells().filter((c) => c === '1.00')).toHaveLength(p === 0 ? 20 : 10);
    expect(m.cells().filter((c) => c === '0')).toHaveLength(p === 0 ? 10 : 20);
    expect(m.host.textContent).not.toContain('NaN');
    expect(s().diverged).toBe(false);
    // Step is refused with the sentence, not called "diverged"
    act(() => s().stepOnce());
    expect(s().diverged).toBe(false);
    expect(m.text('loss-readout-train')).toBe('∞');

    await setBias(0.5);
    expect(m.text('loss-readout-train')).toBe('0.6931');
    expect(m.cells()[0]).toBe('0.50');
    expect(s().probIssue).toBeNull();
  }
  m.done();
});

test('a probability outside 0 to 1 still shows the sentence', async () => {
  const m = await mount();
  await setBias(1.5);
  expect(m.text('loss-readout-prob')).toContain('reached 1.5');
  expect(m.text('loss-readout-train')).toBeUndefined();
  m.done();
});

test('every example right: the loss is 0 and the likelihood 1, on train and validation', async () => {
  const m = await mount();
  // all labels "on time", a few rows held out
  const d = s().dataset;
  act(() => {
    useStore.setState({
      dataset: { ...d, yTrain: new Float32Array(d.yTrain.length) },
    });
  });
  await act(async () => s().reset());
  await setBias(0);
  expect(s().liveLoss?.train).toBe(0);
  for (const [mode, want] of [
    ['mean', '0'],
    ['total', '0'],
    ['likelihood', '1'],
  ] as const) {
    act(() => s().setLossMode(mode));
    expect(m.text('loss-readout-train'), mode).toBe(want);
  }
  expect(m.cells().every((c) => c === '1.00')).toBe(true);
  m.done();
});
