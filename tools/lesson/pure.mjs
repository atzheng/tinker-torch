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
 * Where to compare the loss with its value at `value`: d = `neighbourDistance` to either side,
 * but only inside `range` (the Dial's ends), the values a student can reach. A side that would
 * leave the range is compared at the end itself if that is further than `tol` from `value`, and
 * dropped otherwise. `at` is `value` brought into the range.
 */
export function probePoints(answer, { min, max }) {
  const { value, tol } = answer;
  const d = neighbourDistance(answer);
  const at = Math.min(max, Math.max(min, value));
  const beside = [];
  if (value - d >= min) beside.push(value - d);
  else if (at - min > tol) beside.push(min);
  if (value + d <= max) beside.push(value + d);
  else if (max - at > tol) beside.push(max);
  return { at, beside };
}

/**
 * The claim of a `{ param, value, tol }` answer: the training loss is smallest at `value`. No
 * compared neighbour (`probePoints`) may have a lower loss, and one must have a higher one. For a
 * loss shaped like a parabola this says its minimum is within `tol` of `value`. A neighbour with
 * no loss (NaN) does not count against the answer.
 *
 * `at` is `{ x, loss }` at the value, `beside` the one or two neighbours.
 */
export function judgeMinimum({ param, value }, at, beside) {
  if (Number.isNaN(at.loss)) {
    return { ok: false, reason: `the loss is not a number at ${param}=${num(at.x)}` };
  }
  // An infinite loss (an example with probability 0) has no noise: any finite one is lower.
  const noise = Number.isFinite(at.loss) ? 1e-6 * Math.max(1, Math.abs(at.loss)) : 0;
  const lower = beside.find((b) => b.loss < at.loss - noise);
  if (lower) {
    return {
      ok: false,
      reason: `the loss is lower at ${param}=${num(lower.x)} (${num(lower.loss)}) than at the declared ${num(value)} (${num(at.loss)})`,
    };
  }
  if (!beside.some((b) => b.loss > at.loss + noise)) {
    return {
      ok: false,
      reason: `the loss does not change around ${param}=${num(value)}, so the answer cannot be checked`,
    };
  }
  const others = beside.map((b) => `${num(b.x)} (${num(b.loss)})`).join(' or ');
  const edge = beside.length === 1 ? '; at the end of the Dial, so only one side was compared' : '';
  return {
    ok: true,
    reason: `loss ${num(at.loss)} at ${num(at.x)}, not lower at ${others}${edge}`,
  };
}

/** Value `k` of a dial (`min + k * step`, the last one `max`), without float noise. */
export function dialValue({ min, max, step }, k) {
  const v = Number((min + k * step).toPrecision(12));
  return v > max ? max : v;
}

export const dialCount = ({ min, max, step }) => Math.ceil((max - min) / step - 1e-6);

/** A single Dial with no more values than this is searched one by one. */
export const FULL_SEARCH_MAX = 5000;

/**
 * Looks for dial values whose loss is within `tol` of `target`, for a `{ loss, tol }` answer.
 * `lossAt` takes `{ param: value }`. With `onlyParam` (the model's one parameter has the one
 * Dial) every value is tried, so a miss proves the loss unreachable (`proven`). Otherwise: one
 * dial at a time (a coarse scan, then every value around the best), up to six rounds, and a miss
 * proves nothing. Also returns `lowest`, the smallest loss seen, after a coarse scan of each dial.
 */
export async function searchLoss(lossAt, dials, target, tol, { onlyParam = false } = {}) {
  let lowest = { values: null, loss: Infinity };
  const probe = async (at) => {
    const l = await lossAt(at);
    if (l < lowest.loss) lowest = { values: { ...at }, loss: l };
    return l;
  };
  const values = Object.fromEntries(dials.map((d) => [d.param, d.start]));
  const miss = (l) => (l === target ? 0 : Number.isNaN(l) ? Infinity : Math.abs(l - target));
  const proven = onlyParam && dials.length === 1 && dialCount(dials[0]) <= FULL_SEARCH_MAX;
  let loss = await probe(values);
  for (let round = 0; round < (proven ? 1 : 6) && miss(loss) > tol; round++) {
    const before = miss(loss);
    for (const dial of dials) {
      const n = dialCount(dial);
      const stride = proven ? 1 : Math.max(1, Math.floor(n / 100));
      let best = { value: values[dial.param], loss };
      let bestK = 0;
      const tryK = async (k) => {
        const value = dialValue(dial, k);
        const l = await probe({ ...values, [dial.param]: value });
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
  // Is there a clearly smaller loss than the declared one?
  for (const dial of dials) {
    const n = dialCount(dial);
    const stride = Math.max(1, Math.floor(n / 100));
    for (let k = 0; k <= n; k += stride) {
      await probe({ ...values, [dial.param]: dialValue(dial, k) });
    }
  }
  return { values, loss, proven, lowest };
}
