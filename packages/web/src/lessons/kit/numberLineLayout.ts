/** Pure layout of the `NumberLine`: its x axis, shared with a `LossCurve` under it, and its dots. */
import { niceTicks } from '../../plot/axes.js';
import { cleanFloat, decimalsOf } from './values.js';

/**
 * Space left and right of the axis. A `LossCurve underNumberLine` takes the same, so this holds its
 * y title and tick labels (at most 7 characters, see `formatTick`).
 */
export const AXIS_SIDE = 64;
/** Up to this many rows the dots have numbers beside them. */
export const NUMBERS_UP_TO = 60;
/** A little over the width of one character of a number or tick label. */
const CHAR_W = 7;
/** From a dot's centre to its number, at the largest radius. */
const NUMBER_OFFSET = 10;

/**
 * `AXIS_SIDE`, or more where the number beside a dot at an end is longer. It depends on the target
 * values alone, so the `NumberLine` and the curve under it always agree.
 */
export function axisSide(values: ArrayLike<number>): number {
  let side = AXIS_SIDE;
  if (values.length <= NUMBERS_UP_TO) {
    for (let i = 0; i < values.length; i++) {
      const text = String(cleanFloat(values[i] as number));
      side = Math.max(side, NUMBER_OFFSET + text.length * CHAR_W);
    }
  }
  return side;
}

/** Round ticks with as many decimals as their spacing needs, few enough not to run together. */
export function axisTicks(min: number, max: number, width: number): { at: number; text: string }[] {
  for (let count = Math.min(10, Math.floor(width / 60)); ; count--) {
    const at = niceTicks(min, max, Math.max(1, count));
    const [a, b] = at;
    const d = a === undefined || b === undefined ? undefined : decimalsOf(cleanFloat(b - a));
    const ticks = at.map((t) => ({
      at: t,
      text: d === undefined ? String(cleanFloat(t)) : t.toFixed(d),
    }));
    const widest = Math.max(0, ...ticks.map((t) => t.text.length)) * CHAR_W + 8;
    if (count <= 1 || widest * ticks.length <= width) return ticks;
  }
}

export type DotPlace = {
  /** Index in the values given. */
  i: number;
  value: number;
  /** Height above the axis, in px. */
  up: number;
};

export type DotLayout = {
  dots: DotPlace[];
  radius: number;
  /** One row of the plot per value: misses cannot hide each other and numbers have room. */
  lanes: boolean;
  /** Vertical distance between rows. */
  gap: number;
};

/** The least row height for a row per value, and the tallest a row gets. */
const LANE_MIN = 6;
const LANE_MAX = 56;

/**
 * Places the values in `height` px above the axis, `xOf` giving each one's x in px. With room,
 * every value has a row of its own (smallest at the bottom, equal values in neighbouring rows).
 * Without, dots are stacked only where they would overlap, shrinking and then closing up the
 * rows until the tallest pile fits.
 */
export function placeDots(
  values: ArrayLike<number>,
  xOf: (v: number) => number,
  height: number,
): DotLayout {
  const order = Array.from({ length: values.length }, (_, i) => i).sort(
    (a, b) => (values[a] as number) - (values[b] as number) || a - b,
  );
  const n = order.length;
  const dot = (i: number, up: number): DotPlace => ({ i, value: values[i] as number, up });
  if (n > 0 && height / n >= LANE_MIN) {
    const gap = Math.min(LANE_MAX, height / n);
    const radius = Math.min(7, gap * 0.4);
    return { dots: order.map((i, k) => dot(i, (k + 0.5) * gap)), radius, lanes: true, gap };
  }
  let radius = 4;
  let levels: number[] = [];
  for (;;) {
    const size = 2 * radius + 1;
    const last: number[] = [];
    levels = order.map((i) => {
      const x = xOf(values[i] as number);
      let level = last.findIndex((l) => x - l >= size);
      if (level < 0) level = last.length;
      last[level] = x;
      return level;
    });
    if (last.length * size <= height || radius <= 2) break;
    radius--;
  }
  const count = Math.max(1, ...levels.map((l) => l + 1));
  const gap = Math.min(2 * radius + 1, height / count);
  return {
    dots: order.map((i, k) => dot(i, radius + (levels[k] as number) * gap)),
    radius,
    lanes: false,
    gap,
  };
}

/**
 * How much the arcs of `misses="arcs"` are flattened, the same for every arc and every place of
 * the line, so that an arc's area stays proportional to the miss squared. 1: a half circle. The
 * widest possible miss (`widest` px) then rises at most `room` px.
 */
export function arcFlattening(widest: number, room: number): number {
  return widest > 0 ? Math.min(1, Math.max(0, room) / (widest / 2)) : 1;
}
