// @vitest-environment jsdom
// Lesson names (CONTRACTS.md section 12, "Node names"): every view that names a node uses them.
import { beforeAll, expect, test, vi } from 'vitest';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { addPiece, deleteNode, parseFileText, texToPlain } from '@tinker/core';
import { App } from '../src/App.js';
import { loadEngine } from '../src/engine.js';
import { decodeShare, encodeShare } from '../src/share/shareLink.js';
import { expandSelected, groupSelected } from '../src/state/scalarActions.js';
import { useStore } from '../src/state/store.js';
import { texHtml } from '../src/tex/Tex.js';
import { loadText, saveText } from '../src/topbar/FileMenu.js';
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

(globalThis as { ImageData?: unknown }).ImageData = class {
  data: Uint8ClampedArray;
  constructor(w: number, h: number) {
    this.data = new Uint8ClampedArray(w * h * 4);
  }
};

const s = () => useStore.getState();
const PH = '{\\color{#699C52}\\hat p}';
const NAMES = {
  bias: { symbol: '\\ph(\\text{late})' },
  loss: { title: 'Training loss' },
};
const LESSON = JSON.stringify({
  kind: 'tinker',
  version: 2,
  title: 'names',
  names: NAMES,
  macros: { '\\ph': PH },
  show: {
    tab: 'full',
    ui: [
      'tab-full',
      'equation-strip',
      'panel-loss-1d',
      'panel-step-log',
      'btn-step',
      'file-menu',
      'btn-undo',
    ],
  },
  graph: {
    version: 2,
    nodes: [
      { id: 'bias', type: 'bias' },
      { id: 'y', type: 'target' },
      { id: 'err', type: 'log_loss' },
      { id: 'loss', type: 'mean' },
    ],
    edges: [
      ['bias', 'err.pred'],
      ['y', 'err.target'],
      ['err', 'loss'],
    ],
    predictions: ['bias'],
    loss: 'loss',
    data: { set: 'delivery_late', n: 10, noise: 0.3, val: 0, seed: 239, standardize: false },
    train: { optimizer: 'sgd', lr: 0.15, batch: 'full', seed: 11 },
  },
  params: { bias: 0.5 },
});

beforeAll(async () => {
  await loadEngine();
}, 60000);

test('the lesson names show on every view and no default symbol is left', async () => {
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  act(() => root.render(<App />));
  act(() => {
    expect(loadText(LESSON).message).toBeNull();
  });
  await act(async () => {
    s().stepOnce();
    await new Promise((r) => setTimeout(r, 50));
  });
  act(() => s().select({ kind: 'node', id: 'bias' }));
  const get = (id: string): HTMLElement => {
    const el = host.querySelector<HTMLElement>(`[data-testid="${id}"]`);
    if (!el) throw new Error(`no ${id}`);
    return el;
  };
  // Text a person sees: KaTeX output, with the accent as its own glyph.
  const late = (el: Element) => {
    expect(el.textContent).toContain('late');
    expect(el.textContent).not.toContain('\\');
  };

  late(get('name-bias'));
  expect(get('node-bias').textContent).not.toContain('Bias');
  expect(get('node-loss').textContent).toContain('Training loss');
  expect(get('node-loss').textContent).not.toContain('Mean');
  expect(get('node-bias').getAttribute('aria-label')).toBe('bias p\u0302(late)');

  const pill = get('bias-pill-bias');
  late(pill);
  expect(pill.querySelector('.tk-tex')?.textContent).not.toContain('b');

  const eq = get('model-equation');
  late(eq);
  expect(eq.textContent).not.toMatch(/b1|b\u200b1/);
  for (const t of eq.querySelectorAll('.tk-tex')) {
    expect(t.getAttribute('aria-label')).not.toContain('\\ph');
  }

  const curve = get('loss-curve-1d');
  late(curve);
  expect(curve.textContent).toContain('Training loss');
  expect(curve.textContent).not.toContain('bias');

  const log = get('step-log').querySelector('thead');
  if (!log) throw new Error('no step log rows');
  late(log);
  expect(log.textContent).toContain('Training loss');
  expect([...log.querySelectorAll('th')].map((h) => h.textContent)).not.toContain('b');

  late(get('inspector').querySelector('h2') as Element);
  expect(get('inspector').querySelector('h2 code')).toBeNull();

  // Save, share link, undo.
  const saved = parseFileText(saveText(true));
  expect(saved.ok && 'names' in saved.file && saved.file.names).toEqual(NAMES);
  const link = await encodeShare(saveText(true));
  const shared = await decodeShare(link as string);
  expect(shared.ok && 'macros' in shared.file && shared.file.macros).toEqual({ '\\ph': PH });

  act(() => {
    s().apply(deleteNode(s().graph, 'loss'));
  });
  const after = parseFileText(saveText(false));
  expect(after.ok && 'names' in after.file && after.file.names).toEqual({ bias: NAMES.bias });
  act(() => s().undo());
  expect(s().preset?.names).toEqual(NAMES);

  act(() => {
    loadBundled('lecture1-stage0');
  });
  expect(s().preset?.names).toBeUndefined();
  act(() => s().undo());
  expect(s().preset?.names).toEqual(NAMES);

  act(() => root.unmount());
  host.remove();
});

test('the same macro name renders what each preset defines, and a bad one does not throw', () => {
  expect(texHtml('\\who', { '\\who': 'alice' })).toContain('a');
  expect(texHtml('\\who', { '\\who': 'alice' })).not.toBe(texHtml('\\who', { '\\who': 'bob' }));
  const macros = { '\\who': 'alice' };
  texHtml('\\gdef\\who{eve}\\who', macros);
  expect(macros).toEqual({ '\\who': 'alice' });
  // Deep argument nesting overflows KaTeX's stack rather than raising its own error.
  const wide: Record<string, string> = { '\\zz': '#1' };
  wide['\\za'] = `\\zz{${'#1'.repeat(60)}}`;
  wide['\\zb'] = `\\za{${'#1'.repeat(60)}}`;
  wide['\\zc'] = `\\zb{${'#1'.repeat(60)}}`;
  expect(() => texHtml('\\zc{x}', wide)).not.toThrow();
  expect(() => texHtml('\\frac{', macros)).not.toThrow();
});

function mountApp() {
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  act(() => root.render(<App />));
  return {
    host,
    get: (id: string) => host.querySelector(`[data-testid="${id}"]`),
    done: () => {
      act(() => root.unmount());
      host.remove();
    },
  };
}

const lesson = (over: Record<string, unknown>): string =>
  JSON.stringify({ ...(JSON.parse(LESSON) as object), ...over });
const load = (text: string) =>
  act(() => {
    expect(loadText(text).message).toBeNull();
  });
const step = () =>
  act(async () => {
    s().stepOnce();
    await new Promise((r) => setTimeout(r, 50));
  });

test('a named prediction keeps its name on the stub of the other tab', () => {
  const m = mountApp();
  const parsed = JSON.parse(LESSON) as { show: object };
  load(lesson({ show: { ...parsed.show, tab: 'loss', ui: ['tab-model', 'tab-loss'] } }));
  const ghost = m.get('ghost-bias');
  expect(ghost?.textContent).toContain('late');
  expect(ghost?.textContent).not.toContain('\u0177');
  m.done();
});

const linearModel = lesson({
  names: { linear1: { title: 'Old name' }, loss: { title: 'Training loss' } },
  show: undefined,
  params: undefined,
  graph: {
    version: 2,
    nodes: [
      { id: 'input', type: 'input', columns: ['x1'] },
      { id: 'linear1', type: 'linear', out: 1 },
      { id: 'y', type: 'target' },
      { id: 'sq', type: 'subtract' },
      { id: 'sq2', type: 'square' },
      { id: 'loss', type: 'mean' },
    ],
    edges: [
      ['input', 'linear1'],
      ['linear1', 'sq.a'],
      ['y', 'sq.b'],
      ['sq', 'sq2'],
      ['sq2', 'loss'],
    ],
    predictions: ['linear1'],
    loss: 'loss',
    data: { set: 'line', n: 20, noise: 0.1, val: 0, seed: 1, standardize: false },
    train: { optimizer: 'sgd', lr: 0.1, batch: 'full', seed: 1 },
  },
});

test('a name goes with its node: a later piece that reuses the id does not get it', () => {
  load(linearModel);
  const names = () => Object.keys(s().preset?.names ?? {});
  act(() => {
    s().setOptionEdit('truth-toggle', true, s().loadEpoch);
  });
  act(() => {
    s().apply(deleteNode(s().graph, 'linear1'));
  });
  expect(names()).toEqual(['loss']);
  act(() => {
    s().apply(addPiece(s().graph, { type: 'linear', out: 1, bias: true }));
  });
  expect(s().graph.nodes.some((n) => n.id === 'linear1')).toBe(true);
  expect(names()).toEqual(['loss']);
  act(() => s().undo());
  act(() => s().undo());
  expect(names()).toEqual(['linear1', 'loss']);
  act(() => s().redo());
  expect(names()).toEqual(['loss']);
});

test('expand and group do not pass a name to a different piece', () => {
  load(linearModel);
  const names = () => Object.keys(s().preset?.names ?? {});
  act(() => {
    s().select({ kind: 'node', id: 'linear1' });
    expect(expandSelected()).toBe(true);
  });
  expect(names()).toEqual(['loss']);
  act(() => {
    expect(groupSelected()).toBe(true);
  });
  expect(s().graph.nodes.some((n) => n.type === 'linear')).toBe(true);
  expect(names()).toEqual(['loss']);
  act(() => s().undo());
  act(() => s().undo());
  expect(names()).toEqual(['linear1', 'loss']);
});

test('the prediction picker offers lesson names', () => {
  const m = mountApp();
  const g = (JSON.parse(linearModel) as { graph: Record<string, unknown> }).graph;
  load(
    lesson({
      names: { linear1: { symbol: '\\ph' } },
      show: undefined,
      params: undefined,
      graph: { ...g, predictions: ['linear1', 'sq'] },
    }),
  );
  const options = [...(m.get('prediction-picker')?.querySelectorAll('option') ?? [])];
  expect(options.map((o) => o.textContent)).toEqual(['p\u0302', 'sq']);
  m.done();
});

test('no second column for a prediction that is itself the named parameter', async () => {
  const m = mountApp();
  load(LESSON);
  await step();
  const heads = () =>
    [...(m.get('step-log')?.querySelectorAll('th') ?? [])].map((h) => h.textContent ?? '');
  expect(heads().join('|')).not.toContain('\u0177');
  expect(m.get('step-log-row')?.querySelectorAll('td')).toHaveLength(heads().length);
  load(lesson({ names: undefined }));
  await step();
  expect(heads()).toContain('\u0177');
  m.done();
});

test('two parameters with one title give no duplicate React keys', async () => {
  const errors = vi.spyOn(console, 'error');
  const m = mountApp();
  const parsed = JSON.parse(linearModel) as { graph: object };
  load(
    lesson({
      names: { w1: { title: 'Same' }, w2: { title: 'Same' } },
      show: { tab: 'full', ui: ['tab-full', 'panel-step-log', 'btn-step'] },
      params: undefined,
      graph: {
        ...parsed.graph,
        nodes: [
          { id: 'x', type: 'column', name: 'x1' },
          { id: 'w1', type: 'scalew' },
          { id: 'w2', type: 'scalew' },
          { id: 'y', type: 'target' },
          { id: 'sq', type: 'subtract' },
          { id: 'sq2', type: 'square' },
          { id: 'loss', type: 'mean' },
        ],
        edges: [
          ['x', 'w1'],
          ['w1', 'w2'],
          ['w2', 'sq.a'],
          ['y', 'sq.b'],
          ['sq', 'sq2'],
          ['sq2', 'loss'],
        ],
        predictions: ['w2'],
      },
    }),
  );
  await step();
  expect(m.get('step-log-row')).not.toBeNull();
  expect(errors.mock.calls.filter((c) => String(c[0]).includes('same key'))).toEqual([]);
  errors.mockRestore();
  m.done();
});

test('texToPlain puts macro arguments in place and reads font commands', () => {
  const macros = { '\\E': '\\mathbb{E}[#1]', '\\two': '#1+#2' };
  expect(texToPlain('\\E{x}', macros)).toBe('E[x]');
  expect(texToPlain('\\two{a}b', macros)).toBe('a+b');
  expect(texToPlain('\\mathcal{L}')).toBe('L');
  expect(texToPlain('\\mathbf{W}_{1}')).toBe('W_1');
  expect(texToPlain('\\frac{1}{n}')).toBe('1/n');
});
