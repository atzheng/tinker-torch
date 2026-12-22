import { describe, expect, it } from 'vitest';
import {
  analyse,
  modelEquations,
  parseFile,
  texToPlain,
  type DataInfo,
  type Names,
  type Preset,
} from '../src/index.js';

const PH = '{\\color{#699C52}\\hat p}';
const graph = {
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
  data: { set: 'delivery_late', n: 10, noise: 0, val: 0, seed: 239, standardize: false },
  train: { optimizer: 'sgd', lr: 0.15, batch: 'full', seed: 11 },
};
const file = (extra: Record<string, unknown>) => ({
  kind: 'tinker',
  version: 2,
  title: 't',
  graph,
  ...extra,
});
const error = (extra: Record<string, unknown>): string => {
  const r = parseFile(file(extra));
  return r.ok ? 'ok' : r.error;
};

describe('names and macros in a file', () => {
  it('keeps them', () => {
    const names = { bias: { symbol: '\\ph(\\text{late})' }, loss: { title: 'Training loss' } };
    const r = parseFile(file({ names, macros: { '\\ph': PH } }));
    expect(r.ok && (r.file as Preset).names).toEqual(names);
    expect(r.ok && (r.file as Preset).macros).toEqual({ '\\ph': PH });
  });

  it('refuses bad values with one sentence each', () => {
    const cases: [Record<string, unknown>, RegExp][] = [
      [{ names: [] }, /must be an object/],
      [{ names: { nope: { title: 'a' } } }, /"nope", which is not a piece/],
      [{ names: JSON.parse('{"__proto__": {"title": "a"}}') }, /cannot use "__proto__"/],
      [{ names: { bias: 'p' } }, /must be an object with/],
      [{ names: { bias: {} } }, /must be an object with/],
      [{ names: { bias: { colour: 'red' } } }, /must be an object with/],
      [{ names: { bias: { symbol: 3 } } }, /symbol of "bias" must be text/],
      [{ names: { bias: { symbol: ' ' } } }, /symbol of "bias" is empty/],
      [{ names: { bias: { symbol: 'x'.repeat(81) } } }, /longer than 80/],
      [{ names: { bias: { symbol: '$p$' } } }, /without dollar/],
      [{ names: { bias: { symbol: '\\def\\a{\\a}\\a' } } }, /cannot define macros/],
      [{ names: { bias: { title: 'x'.repeat(41) } } }, /longer than 40/],
      [{ names: { bias: { title: '\\hat p' } } }, /plain text/],
      [{ macros: 'x' }, /must be an object/],
      [{ macros: { ph: 'p' } }, /backslash followed by letters/],
      [{ macros: JSON.parse('{"__proto__": "p"}') }, /backslash followed by letters/],
      [{ macros: { '\\a': 1 } }, /must be text/],
      [{ macros: { '\\a': '' } }, /is empty/],
      [{ macros: { '\\a': 'x'.repeat(201) } }, /longer than 200/],
      [{ macros: { '\\a': '\\gdef\\b{1}' } }, /cannot define macros/],
      [{ macros: { '\\a': '\\a{#1#1}' } }, /refers back to itself/],
      [{ macros: { '\\a': '\\b', '\\b': 'x\\a' } }, /refers back to itself/],
    ];
    for (const [extra, want] of cases) {
      const got = error(extra);
      expect(got).toMatch(want);
      expect(got.endsWith('.')).toBe(true);
    }
  });
});

describe('texToPlain', () => {
  it('reads the slides notation and leaves no backslash', () => {
    expect(texToPlain('\\ph(\\text{late})', { '\\ph': PH })).toBe('p\u0302(late)');
    expect(texToPlain('\\hat{w}_1 + \\eta')).toBe('w\u0302_1 + η');
    expect(texToPlain('\\frac{\\unknown}{2}')).not.toContain('\\');
  });
});

describe('equations with names', () => {
  const parsed = parseFile(file({}));
  if (!parsed.ok) throw new Error(parsed.error);
  const g = parsed.file.graph;
  const data: DataInfo = { columns: [], kind: 'binary', numClasses: 2 };
  const analysis = analyse(g, data);
  const eq = (names?: Names) =>
    modelEquations(g, analysis, data, undefined, names)
      .lines.map((l) => `${l.lhs} = ${l.rhs}`)
      .join(' ; ');

  it('writes the symbols in place of the defaults, also for the prediction', () => {
    expect(eq()).toContain('b_{1}');
    const out = eq({ bias: { symbol: 'q' }, y: { symbol: 'd' } });
    expect(out).toContain('\\hat{y} = q');
    expect(out).toContain('\\mathrm{BCE}\\left(q, {d}_{i}\\right)');
    expect(out).not.toMatch(/b_\{|y_\{i\}/);
  });

  it('gives a named computed value its own line', () => {
    const out = eq({ err: { symbol: 'e' }, loss: { symbol: 'J' } });
    expect(out).toContain('{e} = \\mathrm{BCE}');
    expect(out).toMatch(/\{J\} = \\frac\{1\}\{n\}\\sum_i \{e\}_\{i\}/);
  });

  it('a title alone leaves the equations as they were', () => {
    expect(eq({ loss: { title: 'Training loss' } })).toBe(eq());
  });
});
