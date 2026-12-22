/** Pure placing of the `NumberLine`'s dots. No DOM. */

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
