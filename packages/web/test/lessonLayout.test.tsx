// @vitest-environment jsdom
// Nested `Split` and `Stack` (CONTRACTS.md section 12, "Kit parts"): sizes are not computed here,
// only the flex of each cell; `pnpm lesson check` measures them in Chrome.
import { act, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test } from 'vitest';
import { Split, Stack } from '../src/lessons/kit/Layout.js';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** Renders, and returns the flex and least width of the cell around the element with this id. */
function cells(view: ReactNode) {
  const el = document.createElement('div');
  act(() => createRoot(el).render(view));
  return (id: string) => {
    const style = el.querySelector(`#${id}`)?.parentElement?.style;
    return [style?.flex, style?.minWidth];
  };
}

test("shares mean nothing along the dimension an 'auto' cell takes from its content", () => {
  const cell = cells(
    <Stack sizes={['auto', 1]}>
      <Stack>
        <Split sizes={[2, 1]}>
          <Stack>
            <i id="deep" />
          </Stack>
          <i id="side" />
        </Split>
      </Stack>
      <Split>
        <i id="shared" />
      </Split>
    </Stack>,
  );
  // Height comes from the content, two layouts down; width is still shared.
  expect(cell('deep')).toEqual(['0 0 auto', '']);
  expect(cell('side')).toEqual(['1 1 0px', '']);
  expect(cell('shared')).toEqual(['1 1 0px', '']);
});

test("an 'auto' cell of a Split, and what is in it, has a least width", () => {
  const cell = cells(
    <Split sizes={['auto', 1]}>
      <Split>
        <i id="inner" />
      </Split>
      <Stack>
        <i id="rest" />
      </Stack>
    </Split>,
  );
  expect(cell('inner')).toEqual(['0 0 auto', '240px']);
  expect(cell('rest')).toEqual(['1 1 0px', '']);
});
