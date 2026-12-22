import { expect, test } from 'vitest';
import { connect, parseFile, type Graph } from '@tinker/core';
import model from '../src/lessons/l1-mean/model.json';
import { formatTick, niceTicks } from '../src/plot/axes.js';
import { AXIS_SIDE, axisSide } from '../src/lessons/kit/numberLineLayout.js';
import { isSquaredError } from '../src/lessons/kit/squaredError.js';

const graph = (): Graph => {
  const parsed = parseFile(model);
  if (!parsed.ok) throw new Error(parsed.error);
  return parsed.file.graph;
};
const wired = (g: Graph, from: string, to: string): Graph => {
  const r = connect(g, from, to);
  if (!r.ok) throw new Error(r.error);
  return r.graph;
};

test('squared error is read from the graph', () => {
  expect(isSquaredError(graph(), 'bias')).toBe(true);
  expect(isSquaredError(wired(graph(), 'abs', 'loss'), 'bias')).toBe(false);
  expect(isSquaredError(wired(wired(graph(), 'abs', 'loss'), 'err', 'loss'), 'bias')).toBe(true);
  // The difference of the other way round is the same error; one of two targets is not.
  expect(isSquaredError(wired(wired(graph(), 'y', 'diff.a'), 'bias', 'diff.b'), 'bias')).toBe(true);
  expect(isSquaredError(wired(graph(), 'y', 'diff.a'), 'bias')).toBe(false);
});

test('the shared margin grows only for a number too long for it', () => {
  expect(axisSide([22, 47])).toBe(AXIS_SIDE);
  expect(axisSide([-12.345678, 47])).toBe(10 + 9 * 7);
  // Too many rows for numbers beside the dots.
  expect(axisSide(new Array(61).fill(-12.345678))).toBe(AXIS_SIDE);
});

test('a y tick label is at most 7 characters, which the margin holds', () => {
  for (let e = -8; e <= 12; e++) {
    for (const m of [-7.5, -1, 1, 1.5, 2, 3, 5, 7.5]) {
      for (const t of niceTicks(Math.min(0, m * 10 ** e), Math.max(0, m * 10 ** e), 4)) {
        expect(formatTick(t).length).toBeLessThanOrEqual(7);
      }
    }
  }
});
