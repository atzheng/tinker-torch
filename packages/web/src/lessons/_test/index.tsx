import { useState } from 'react';
import { Split, Stack, defineLesson } from '../kit/index.js';
import model from './model.json';

/** A lesson for development and tests only (the folder starts with `_`; see `registry.ts`). */
function View() {
  const [count, setCount] = useState(0);
  return (
    <Split>
      <Stack sizes={['auto', 1]}>
        <h1>Test lesson</h1>
        <p>
          <button type="button" onClick={() => setCount(count + 1)}>
            Pressed {count} times
          </button>
        </p>
      </Stack>
      <canvas style={{ flex: '1 1 0', minWidth: 0, minHeight: 0, width: '100%' }} />
    </Split>
  );
}

export default defineLesson({
  slug: '_test',
  title: 'Test lesson',
  model,
  view: View,
  answer: { param: 'bias', value: 0.3, tol: 0.005 },
});
