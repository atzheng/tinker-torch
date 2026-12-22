// @vitest-environment jsdom
// tinker-3c8: a page opened directly on a stage route (its own file: startRouting runs once).
import { expect, test } from 'vitest';
import { presetTitle } from '../src/presets/index.js';
import { startRouting } from '../src/routes/useRoute.js';
import { useStore } from '../src/state/store.js';
import { mlpGraph } from './mlpGraph.js';

test('Undo right after starting on a stage route clears the hash', () => {
  const s = () => useStore.getState();
  s().loadGraph(mlpGraph());
  window.history.replaceState(null, '', '#/lecture1/stage1');
  const stop = startRouting();
  expect(s().preset?.title).toBe(presetTitle('lecture1-stage1'));
  s().undo(); // the very next store change
  expect(s().preset).toBeNull();
  expect(window.location.hash).toBe('');
  stop();
});
