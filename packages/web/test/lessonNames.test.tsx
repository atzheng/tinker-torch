// @vitest-environment jsdom
// Lesson names (CONTRACTS.md section 12, "Node names"): every view that names a node uses them.
import { beforeAll, expect, test } from 'vitest';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { deleteNode, parseFileText } from '@tinker/core';
import { App } from '../src/App.js';
import { loadEngine } from '../src/engine.js';
import { decodeShare, encodeShare } from '../src/share/shareLink.js';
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
