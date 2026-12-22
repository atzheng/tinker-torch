import assert from 'node:assert/strict';
import { test } from 'node:test';
import { USAGE, dialValue, judgeMinimum, oneLine, parseArgs, searchLoss } from './pure.mjs';

/** Mean log loss of one probability for 3 late of 10, the data of l1-dial. */
const loss = (p) => -(0.3 * Math.log(p) + 0.7 * Math.log(1 - p));
const judge = (value, tol = 0.005) =>
  judgeMinimum({ param: 'bias', value, tol }, loss(value), [
    loss(value - 2 * tol),
    loss(value + 2 * tol),
  ]);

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
  assert.equal(judgeMinimum({ param: 'w', value: 1, tol: 0.1 }, 2, [2, 2]).ok, false);
  assert.equal(judgeMinimum({ param: 'w', value: 0, tol: 0.1 }, 1, [NaN, 2]).ok, true);
});

test('a loss answer is searched for on the dials', async () => {
  const dials = [{ param: 'bias', min: 0, max: 1, step: 0.01, start: 0.5 }];
  const found = await searchLoss((v) => loss(v.bias), dials, loss(0.3), 1e-4);
  assert.equal(found.values.bias, 0.3);
  const none = await searchLoss((v) => loss(v.bias), dials, 0.1, 1e-4);
  assert.equal(none.values.bias, 0.3);
});

test('helpers', () => {
  assert.equal(dialValue({ min: 0, max: 1, step: 0.01 }, 30), 0.3);
  assert.equal(oneLine('a\n  b\x1b[31m c\x1b[0m'), 'a b c');
});
