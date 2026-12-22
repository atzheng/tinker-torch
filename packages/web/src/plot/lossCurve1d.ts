/** Pure helpers for the 1-D loss curve panel (tinker-6t7.2): the parameter list, range, tangent. No DOM. */
import { nameOfNode, type HostParams, type Names, type NodeId } from '@tinker/core';

/** Points of the swept curve. */
export const CURVE_N = 160;
/** Minimum half-width of the range around the current value. */
export const CURVE_MIN_HALF = 3;
/** Largest half-width the range follows the visited values to; beyond it the last range is kept. */
export const CURVE_MAX_HALF = 100;
/** The picker lists at most this many parameters. */
export const MAX_PARAMS = 200;

export type CurveAxis = { node: NodeId; tensor: 'W' | 'b'; index: number };
export type CurveParam = {
  axis: CurveAxis;
  key: string;
  value: number;
  label: string;
  /** Set when a lesson names the node: the label is then drawn as TeX or reduced, never stripped. */
  named?: boolean;
  /** One entry of several in its tensor. */
  multi?: boolean;
};

export const axisKey = (a: CurveAxis): string => `${a.node}:${a.tensor}:${a.index}`;

/**
 * Every scalar entry of the model, in the order of `order` (weights then biases of each piece).
 * The label is the piece's name and the parameter's symbol, as `$...$` text: `bias $b$`,
 * `lin1 $W_{2}$` (subscript only when the tensor has several entries). A lesson's title replaces
 * the piece name; its symbol replaces the whole label of a node's `W` (or of a Bias's `b`).
 */
export function listParams(
  host: HostParams,
  order: readonly NodeId[],
  names?: Names,
): CurveParam[] {
  const out: CurveParam[] = [];
  for (const node of order) {
    const p = Object.hasOwn(host, node) ? host[node] : undefined;
    if (!p) continue;
    const lesson = nameOfNode(names, node);
    const name = lesson?.title ?? node.replace(/\$/g, '');
    for (const tensor of ['W', 'b'] as const) {
      const arr = tensor === 'W' ? p.W : p.b;
      if (!arr) continue;
      for (let index = 0; index < arr.length; index++) {
        const sym = arr.length > 1 ? `${tensor}_{${index + 1}}` : tensor;
        const axis: CurveAxis = { node, tensor, index };
        // A Linear's symbol names W; its bias keeps `b`.
        const own = tensor === 'W' || !p.W ? lesson?.symbol : undefined;
        const symbolled =
          own === undefined
            ? undefined
            : arr.length > 1
              ? `\${{${own}}}_{${index + 1}}$`
              : `$${own}$`;
        out.push({
          axis,
          key: axisKey(axis),
          value: arr[index] ?? 0,
          label: symbolled ?? `${name} $${sym}$`,
          ...(lesson ? { named: true, multi: arr.length > 1 } : {}),
        });
        if (out.length >= MAX_PARAMS) return out;
      }
    }
  }
  return out;
}

export type Visited = { min: number; max: number };

/** Adds `v` to the visited interval; a non-finite value is ignored. Returns a new object only when it grows. */
export function visit(prev: Visited | null, v: number): Visited | null {
  if (!Number.isFinite(v)) return prev;
  if (!prev) return { min: v, max: v };
  if (v >= prev.min && v <= prev.max) return prev;
  return { min: Math.min(prev.min, v), max: Math.max(prev.max, v) };
}

/**
 * Axis range: `prev` while it still holds the visited interval and the current value; otherwise a
 * window centred on `cur` with half-width `max(CURVE_MIN_HALF, 1.25 x` the farthest visited value`)`.
 * A run that runs off past `CURVE_MAX_HALF` keeps the last range (the dot may then leave it).
 */
export function nextAxisRange(
  prev: [number, number] | null,
  visited: Visited,
  cur: number,
): [number, number] | null {
  if (!Number.isFinite(cur)) return prev;
  if (prev && visited.min >= prev[0] && visited.max <= prev[1] && cur >= prev[0] && cur <= prev[1])
    return prev;
  const half = Math.max(
    CURVE_MIN_HALF,
    1.25 * Math.max(Math.abs(visited.min - cur), Math.abs(visited.max - cur)),
  );
  if (half > CURVE_MAX_HALF && prev) return prev;
  return [cur - half, cur + half];
}

/** `n` evenly spaced values from lo to hi inclusive. */
export function sweep(lo: number, hi: number, n: number): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = n > 1 ? lo + ((hi - lo) * i) / (n - 1) : lo;
  return out;
}

/**
 * Values to evaluate: all of the range, or with `exploredOnly` only the part of it inside the
 * visited interval (none while a single value has been visited).
 */
export function sweepValues(
  range: [number, number],
  visited: Visited,
  exploredOnly: boolean,
): Float32Array {
  if (!exploredOnly) return sweep(range[0], range[1], CURVE_N);
  const lo = Math.max(range[0], visited.min);
  const hi = Math.min(range[1], visited.max);
  if (!(hi > lo)) return new Float32Array(0);
  const frac = (hi - lo) / (range[1] - range[0]);
  return sweep(lo, hi, Math.max(2, Math.round(CURVE_N * frac)));
}

export type YRange = { lo: number; hi: number };

/**
 * Vertical range: the finite curve values and the current loss. A very steep tail (the log loss
 * far from its minimum) is cut at three times the 90th-percentile height above the minimum.
 */
export function yRange(curve: Float32Array, now: number | null): YRange {
  const v: number[] = [];
  for (const x of curve) if (Number.isFinite(x)) v.push(x);
  const nowOk = now !== null && Number.isFinite(now);
  if (nowOk) v.push(now);
  if (v.length === 0) return { lo: 0, hi: 1 };
  const sorted = v.sort((p, q) => p - q);
  const min = sorted[0] ?? 0;
  const max = sorted[sorted.length - 1] ?? min;
  const p90 = sorted[Math.min(sorted.length - 1, Math.floor(0.9 * sorted.length))] ?? max;
  let hi = Math.min(max, min + 3 * Math.max(p90 - min, 1e-6));
  if (nowOk) hi = Math.max(hi, now);
  // a flat curve (a parameter the loss barely reads) still gets a readable axis and tangent
  hi = Math.max(hi, min + 0.05 * Math.max(1, Math.abs(min)));
  const pad = 0.05 * (hi - min);
  return { lo: min - pad, hi: hi + pad };
}

/**
 * Tangent segment at (x0, y0) with `slope`, over x0 +- `halfWidth`, in data units; null when the
 * slope or the point is not finite.
 */
export function tangent(
  x0: number,
  y0: number,
  slope: number,
  halfWidth: number,
): { x1: number; y1: number; x2: number; y2: number } | null {
  if (![x0, y0, slope, halfWidth].every(Number.isFinite)) return null;
  return {
    x1: x0 - halfWidth,
    y1: y0 - slope * halfWidth,
    x2: x0 + halfWidth,
    y2: y0 + slope * halfWidth,
  };
}

/**
 * Vertical range of a lesson's curve, from the curve over the whole axis: it keeps still while the
 * dial moves, and its ends say nothing about where the minimum is. It starts at 0 (below only for a
 * negative loss) and ends at a round number about 1.6 times the median, which cuts a steep tail.
 */
export function stableYRange(curve: Float32Array): YRange {
  const v = Array.from(curve)
    .filter((x) => Number.isFinite(x))
    .sort((p, q) => p - q);
  if (v.length === 0) return { lo: 0, hi: 1 };
  const lo = Math.min(0, v[0] as number);
  const want = 1.6 * (v[Math.floor(v.length / 2)] as number);
  if (!(want > 0)) return { lo, hi: lo + 1 };
  const base = 10 ** Math.floor(Math.log10(want));
  const hi = base * ([1, 1.5, 2, 3, 5, 7.5].find((m) => m * base >= want) ?? 10);
  return { lo, hi };
}

/** Painted stretches of an axis, low to high and apart; a lone visited value has equal ends. */
export type Pieces = [number, number][];

/** `pieces` with the stretch between `a` and `b` added, joined to what it touches. */
export function addPiece(pieces: Pieces, a: number, b: number): Pieces {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return pieces;
  let [lo, hi] = a <= b ? [a, b] : [b, a];
  const out: Pieces = [];
  for (const [x, y] of pieces) {
    if (y < lo - 1e-6 || x > hi + 1e-6) out.push([x, y]);
    else [lo, hi] = [Math.min(lo, x), Math.max(hi, y)];
  }
  out.push([lo, hi]);
  return out.sort((p, q) => p[0] - q[0]);
}

/**
 * The painted part of a curve swept on `grid`: each piece with its two ends (whose losses are
 * `ends`, two per piece) and the grid between, the pieces separated by a NaN so the pen lifts.
 * Pieces too narrow to see as a line are also returned as points.
 */
export function paintPieces(
  grid: Float32Array,
  curve: Float32Array,
  pieces: Pieces,
  ends: Float32Array,
): { values: Float32Array; curve: Float32Array; dots: [number, number][] } {
  const values: number[] = [];
  const ys: number[] = [];
  const dots: [number, number][] = [];
  const narrow = ((grid[grid.length - 1] ?? 0) - (grid[0] ?? 0)) / 300;
  pieces.forEach(([from, to], k) => {
    const first = ends[2 * k] ?? Number.NaN;
    if (to - from <= narrow) dots.push([from, first]);
    values.push(from);
    ys.push(first);
    grid.forEach((x, i) => {
      if (x > from && x < to) {
        values.push(x);
        ys.push(curve[i] ?? Number.NaN);
      }
    });
    values.push(to, to);
    ys.push(ends[2 * k + 1] ?? Number.NaN, Number.NaN);
  });
  return { values: Float32Array.from(values), curve: Float32Array.from(ys), dots };
}

/** At most as wide as `-999.999`, the width the panel's header reserves (LossCurve1D.module.css). */
export function formatSlope(s: number): string {
  if (!Number.isFinite(s)) return '—';
  if (Math.abs(s) < 1000) return s.toFixed(3);
  return Math.abs(s) < 1e6 ? s.toFixed(0) : s.toExponential(2);
}
