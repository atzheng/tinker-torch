import { fileURLToPath } from 'node:url';
import { ESLint } from 'eslint';
import { expect, test } from 'vitest';

const root = fileURLToPath(new URL('../../..', import.meta.url));
const eslint = new ESLint({ cwd: root });

async function errors(code: string, path = 'x/index.tsx'): Promise<number> {
  const [r] = await eslint.lintText(code, {
    filePath: `${root}packages/web/src/lessons/${path}`,
  });
  return r?.messages.filter((m) => m.ruleId === 'tinker/lesson-imports').length ?? -1;
}

test('a lesson may import react, its own folder and the kit', async () => {
  const ok = [
    "import { useState } from 'react';",
    "import { Split } from '../kit';",
    "import { Stack } from '../kit/index.js';",
    "import model from './model.json';",
    "export * from './parts/a.js';",
  ];
  expect(await errors(ok.join('\n'))).toBe(0);
  expect(await errors("import x from '../model.json';", 'x/parts/a.ts')).toBe(0);
}, 30000);

test('a lesson may import nothing else', async () => {
  for (const code of [
    "import { useStore } from '../../state/store.js';",
    "import type { Store } from '../../state/store.js';",
    "import { createEngine } from '@tinker/engine';",
    "import { sample } from '@tinker/core';",
    "import { createRoot } from 'react-dom/client';",
    "import { Split } from '../kit/Layout.js';",
    "import other from '../other/index.js';",
    "import { a } from './../../state/a.js';",
    "export { useStore } from '../../state/store.js';",
    "const a = () => import('../../state/store.js');",
    'const a = (p: string) => import(p);',
    "type S = import('../../state/store.js').Store;",
    "const m = import.meta.glob('../../../state/*.ts');",
    "const m = import.meta.glob(['./*.ts', '../../state/*.ts']);",
    "const m = import.meta.glob('./**/../../../state/*.ts');",
    "const m = import.meta.glob('/src/state/*.ts');",
    "const m = import.meta.glob('./*.ts', { base: '../../state' });",
    'const g = import.meta.glob;',
    "const u = new URL('../../state/store.ts', import.meta.url);",
    'const u = (p: string) => new URL(p, import.meta.url);',
  ])
    expect(await errors(code), code).toBe(1);
}, 30000);

test('a lesson may not import a test file, which may import anything', async () => {
  for (const code of [
    "import { useStore } from './x.test.js';",
    "import type { Store } from './parts/x.test';",
    "export * from './x.test.ts';",
    "const a = () => import('./x.test.mjs');",
    "type S = import('./x.test.tsx').Store;",
  ])
    expect(await errors(code), code).toBe(1);
}, 30000);

test('globs and asset URLs inside the own folder are fine', async () => {
  const ok = [
    "const m = import.meta.glob(['./parts/*.ts', '!./parts/b.ts']);",
    "const u = new URL('./cat.png', import.meta.url);",
    "const v = new URL('https://example.org/');",
  ];
  expect(await errors(ok.join('\n'))).toBe(0);
}, 30000);

test('.js and .jsx files in a lesson are linted too', async () => {
  for (const file of ['x/a.js', 'x/a.jsx', 'x/parts/a.mjs'])
    expect(await errors("import { a } from '../../state/a.js';", file), file).toBe(1);
}, 30000);

test('the kit itself may import the app', async () => {
  expect(await errors("import { useStore } from '../../state/store.js';", 'kit/a.ts')).toBe(0);
});
