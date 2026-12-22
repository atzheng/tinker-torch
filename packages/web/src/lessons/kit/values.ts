/** Pure number helpers of the lesson kit. No DOM, no store. */

/** Decimal places needed to write `x` (at most 12). */
export function decimalsOf(x: number): number {
  let d = 0;
  while (d < 12 && Math.abs(Math.round(x * 10 ** d) - x * 10 ** d) > 1e-9 * 10 ** d * Math.abs(x))
    d++;
  return d;
}

/** A 1, 2 or 5 step of about a hundredth of the range. */
export function defaultStep(min: number, max: number): number {
  const raw = (max - min) / 100;
  const base = 10 ** Math.floor(Math.log10(raw));
  const nice = [1, 2, 5, 10].find((m) => m * base >= raw * 0.999) ?? 10;
  return Number((nice * base).toPrecision(1));
}

// A dial's values are `min + k * step` below `max`, and `max` itself: `count` is its index.
const countOf = (min: number, max: number, step: number) => Math.ceil((max - min) / step - 1e-6);

function gridValue(i: number, min: number, max: number, step: number): number {
  if (i <= 0) return min;
  if (i >= countOf(min, max, step)) return max;
  return Number((min + i * step).toFixed(Math.max(decimalsOf(step), decimalsOf(min))));
}

/** The dial value nearest `v`, without float noise (0.3, not 0.30000000000000004). */
export function snapToStep(v: number, min: number, max: number, step: number): number {
  if (!(v > min)) return min;
  if (v >= max) return max;
  const x = gridValue(Math.round((v - min) / step), min, max, step);
  return max - v < Math.abs(v - x) ? max : x;
}

/** The dial value `n` values above `v` (below for a negative `n`): up and down visit the same ones. */
export function stepValue(v: number, n: number, min: number, max: number, step: number): number {
  // 1e-4 of a step: a stored float32 is on the value it was written from.
  const at = v > max - step * 1e-4 ? countOf(min, max, step) : (v - min) / step;
  const from = n > 0 ? Math.floor(at + 1e-4) : Math.ceil(at - 1e-4);
  return gridValue(from + n, min, max, step);
}

/** A stored float32 as the number a person typed: 0.30000001192 is 0.3. */
export const cleanFloat = (v: number): number => Number(v.toPrecision(7));

/**
 * A dial's value: the step's decimals when the value is on them, else (and for a step such as 1/3,
 * whose decimals do not end) 4 significant figures.
 */
export function showValue(v: number, step: number): string {
  if (!Number.isFinite(v)) return String(v);
  const d = decimalsOf(step);
  const fixed = v.toFixed(Math.min(d, 20));
  return d <= 6 && Math.abs(v - Number(fixed)) <= 1e-6 * Math.max(1, Math.abs(v))
    ? fixed
    : String(Number(v.toPrecision(4)));
}

/**
 * Log loss at a prediction of exactly 0 or 1 is `0 * log 0` for the examples it got right, which
 * the engine returns as NaN. Their loss is 0. (The examples it got wrong are already Infinity.)
 * `predictions` holds one value per example, or a single value for a model with no inputs.
 */
export function zeroWhereRight(
  losses: Float32Array,
  y: ArrayLike<number>,
  predictions: ArrayLike<number>,
): Float32Array {
  return losses.map((l, i) => {
    const p = predictions[predictions.length === 1 ? 0 : i];
    return Number.isNaN(l) && (p === 0 || p === 1) && y[i] === p ? 0 : l;
  });
}

/** The mean of the losses: Infinity when any is, NaN when any is NaN. */
export function meanLoss(losses: Float32Array): number {
  let sum = 0;
  for (const l of losses) sum += l;
  return losses.length === 0 ? Number.NaN : sum / losses.length;
}
