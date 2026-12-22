// Pure helpers of `pnpm lesson`: no files, no browser. Tests: pure.test.mjs.

export const USAGE = 'usage: pnpm lesson check <slug> | pnpm lesson list';

/** `['check', 'l1-dial']` or `['list']`; anything else is `{ error }`. */
export function parseArgs(argv) {
  const [command, ...rest] = argv.filter((a) => a !== '--');
  if (command === 'list' && rest.length === 0) return { command };
  if (command === 'check' && rest.length === 1) return { command, slug: rest[0] };
  return { error: USAGE };
}

const COLOURS = new RegExp(`${String.fromCharCode(27)}\\[[0-9;]*m`, 'g');

/** One line, without colour codes, at most `max` characters. */
export function oneLine(text, max = 300) {
  const s = String(text).replace(COLOURS, '').replace(/\s+/g, ' ').trim();
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

/** A loss or parameter value for a message. */
export const num = (x) => (Number.isFinite(x) ? String(Number(x.toPrecision(5))) : String(x));

/** The distance to the two neighbours a `param` answer is compared with. */
export const neighbourDistance = ({ value, tol }) =>
  Math.max(2 * tol, 1e-3 * Math.max(1, Math.abs(value)));

/**
 * The claim of a `{ param, value, tol }` answer: the training loss is smallest at `value`. With
 * d = `neighbourDistance`, neither loss(value - d) nor loss(value + d) may be below loss(value).
 * For a loss shaped like a parabola this says its minimum is within d / 2 (= tol) of `value`.
 * A neighbour with no loss (NaN, e.g. a probability below 0) does not count against the answer.
 *
 * `at` and `beside` are losses: `at` at value, `beside` = [at value - d, at value + d].
 */
export function judgeMinimum({ param, value, tol }, at, beside) {
  const d = neighbourDistance({ value, tol });
  const xs = [value - d, value + d];
  if (Number.isNaN(at)) {
    return { ok: false, reason: `the loss is not a number at ${param}=${num(value)}` };
  }
  const noise = 1e-6 * Math.max(1, Math.abs(at));
  const lower = beside.findIndex((l) => l < at - noise);
  if (lower >= 0) {
    return {
      ok: false,
      reason: `the loss is lower at ${param}=${num(xs[lower])} (${num(beside[lower])}) than at the declared ${num(value)} (${num(at)})`,
    };
  }
  if (!beside.some((l) => l > at + noise)) {
    return {
      ok: false,
      reason: `the loss does not change around ${param}=${num(value)}, so the answer cannot be checked`,
    };
  }
  return {
    ok: true,
    reason: `loss ${num(at)} at ${num(value)}, not lower at ${num(xs[0])} (${num(beside[0])}) or ${num(xs[1])} (${num(beside[1])})`,
  };
}

/** Value `k` of a dial (`min + k * step`, the last one `max`), without float noise. */
export function dialValue({ min, max, step }, k) {
  const v = Number((min + k * step).toPrecision(12));
  return v > max ? max : v;
}

export const dialCount = ({ min, max, step }) => Math.ceil((max - min) / step - 1e-6);

/**
 * Looks for dial values whose loss is within `tol` of `target`, for a `{ loss, tol }` answer: one
 * dial at a time (a coarse scan, then every value around the best), up to six rounds. `lossAt`
 * takes `{ param: value }`. Returns the closest found; a miss is not proof that there is none.
 */
export async function searchLoss(lossAt, dials, target, tol) {
  const values = Object.fromEntries(dials.map((d) => [d.param, d.start]));
  const miss = (l) => (l === target ? 0 : Number.isNaN(l) ? Infinity : Math.abs(l - target));
  let loss = await lossAt(values);
  for (let round = 0; round < 6 && miss(loss) > tol; round++) {
    const before = miss(loss);
    for (const dial of dials) {
      const n = dialCount(dial);
      const stride = Math.max(1, Math.floor(n / 100));
      let best = { value: values[dial.param], loss };
      let bestK = 0;
      const tryK = async (k) => {
        const value = dialValue(dial, k);
        const l = await lossAt({ ...values, [dial.param]: value });
        if (miss(l) < miss(best.loss)) {
          best = { value, loss: l };
          bestK = k;
        }
      };
      for (let k = 0; k <= n && miss(best.loss) > tol; k += stride) await tryK(k);
      if (miss(best.loss) > tol) await tryK(n);
      const from = bestK;
      for (let k = from - stride; k <= from + stride && miss(best.loss) > tol; k++) {
        if (k >= 0 && k <= n) await tryK(k);
      }
      values[dial.param] = best.value;
      loss = best.loss;
      if (miss(loss) <= tol) break;
    }
    if (!(miss(loss) < before)) break;
  }
  return { values, loss };
}
