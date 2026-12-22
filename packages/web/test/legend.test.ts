import { expect, test } from 'vitest';
import { drawLegend, MARGINS } from '../src/plot/draw.js';
import type { PlotColors } from '../src/plot/color.js';

/** The label positions of a three-entry legend; every letter is 6 px wide. */
function labels(maxX?: number): [string, number, number][] {
  const at: [string, number, number][] = [];
  const ctx = new Proxy(
    {
      measureText: (s: string) => ({ width: 6 * s.length }),
      fillText: (s: string, x: number, y: number) => void at.push([s, x, y]),
    },
    { get: (o, k) => (k in o ? o[k as keyof typeof o] : () => {}), set: () => true },
  ) as unknown as CanvasRenderingContext2D;
  const items = ['loss', 'now', 'slope'].map((label) => ({
    label,
    color: '',
    kind: 'line' as const,
  }));
  drawLegend(ctx, {} as PlotColors, MARGINS, items, maxX);
  return at;
}

test('a legend is one row where it fits and wraps where it does not', () => {
  const one = labels();
  expect(new Set(one.map(([, , y]) => y)).size).toBe(1);
  expect(labels(400)).toEqual(one);
  const [loss, now, slope] = labels(160);
  expect(now?.[2]).toBe(loss?.[2]);
  expect(slope).toEqual(['slope', loss?.[1], (loss?.[2] ?? 0) + 14]);
});
