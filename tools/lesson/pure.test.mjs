import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  USAGE,
  dialValue,
  judgeMinimum,
  oneLine,
  parseArgs,
  probePoints,
  searchLoss,
} from './pure.mjs';

/** Mean log loss of one probability for 3 late of 10, the data of l1-dial. */
const loss = (p) => -(0.3 * Math.log(p) + 0.7 * Math.log(1 - p));
const judge = (value, tol = 0.005, range = { min: 0, max: 1 }, f = loss) => {
  const answer = { param: 'bias', value, tol };
  const { at, beside } = probePoints(answer, range);
  const point = (x) => ({ x, loss: f(x) });
  return judgeMinimum(answer, point(at), beside.map(point));
};

test('arguments', () => {
  assert.deepEqual(parseArgs(['check', 'l1-dial']), { command: 'check', slug: 'l1-dial' });
  assert.deepEqual(parseArgs(['list']), { command: 'list' });
  assert.deepEqual(parseArgs(['check']), { error: USAGE });
  assert.deepEqual(parseArgs(['list', 'x']), { error: USAGE });
});

test('a param answer is the smallest loss among its neighbours', () => {
  assert.equal(judge(0.3).ok, true);
  assert.equal(judge(0.303).ok, true);
  assert.match(judge(0.4).reason, /lower at bias=0\.39/);
  assert.match(judge(0.31).reason, /lower at bias=0\.3 /);
  const flat = judge(0.5, 0.1, { min: 0, max: 1 }, () => 2);
  assert.match(flat.reason, /does not change/);
});

test('at an end of the Dial only the side inside it is compared', () => {
  const all = (late) => (p) => -Math.log(late ? p : 1 - p);
  for (const [value, f] of [
    [0, all(false)],
    [1, all(true)],
  ]) {
    const answer = { param: 'bias', value, tol: 0.005 };
    assert.equal(probePoints(answer, { min: 0, max: 1 }).beside.length, 1);
    assert.match(judge(value, 0.005, undefined, f).reason, /only one side/);
  }
  assert.match(judge(0, 0.005).reason, /lower at bias=0\.01/); // Infinity at 0
  assert.equal(judge(1, 0.35).ok, false);
  const near = probePoints({ value: 0.008, tol: 0.005 }, { min: 0, max: 1 }).beside;
  assert.deepEqual(near.map(String), ['0', String(0.008 + 0.01)]);
});

test('a loss answer is searched for on the dials', async () => {
  const dials = [{ param: 'bias', min: 0, max: 1, step: 0.01, start: 0.5 }];
  const found = await searchLoss((v) => loss(v.bias), dials, loss(0.3), 1e-4);
  assert.equal(found.values.bias, 0.3);
  const above = await searchLoss((v) => loss(v.bias), dials, 0.65, 0.005);
  assert.equal(above.lowest.values.bias, 0.3);
  const none = await searchLoss((v) => loss(v.bias), dials, 0.1, 1e-4, { onlyParam: true });
  assert.equal(none.proven, true);
  assert.equal(none.values.bias, 0.3);
  const two = [...dials, { param: 'w', min: 0, max: 1, step: 0.01, start: 0 }];
  const unsure = await searchLoss((v) => loss(v.bias) + v.w, two, 0.1, 1e-4, { onlyParam: true });
  assert.equal(unsure.proven, false);
});

test('helpers', () => {
  assert.equal(dialValue({ min: 0, max: 1, step: 0.01 }, 30), 0.3);
  assert.equal(oneLine('a\n  b\x1b[31m c\x1b[0m'), 'a b c');
});
