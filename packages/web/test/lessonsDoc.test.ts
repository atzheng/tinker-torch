import { expect, test } from 'vitest';
import doc from '../../../LESSONS.md?raw';
import view from '../src/lessons/l1-dial/index.tsx?raw';
import model from '../src/lessons/l1-dial/model.json?raw';

// LESSONS.md prints the l1-dial lesson in full: change one and change the other.
test('the example in LESSONS.md is the real l1-dial lesson', () => {
  expect(doc).toContain('```tsx\n' + view + '```');
  expect(doc).toContain('```json\n' + model + '```');
});
