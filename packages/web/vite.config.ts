import react from '@vitejs/plugin-react';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

/**
 * KaTeX's CSS lists woff2, woff and ttf for every font; browsers use woff2, so drop the other two
 * and keep ~800 kB of unused fonts out of dist.
 */
const katexWoff2Only: Plugin = {
  name: 'katex-woff2-only',
  enforce: 'pre',
  transform(code, id) {
    if (!/katex[\\/]dist[\\/]katex(\.min)?\.css/.test(id)) return null;
    return code.replace(
      /,url\([^)]*\.woff\) format\("woff"\),url\([^)]*\.ttf\) format\("truetype"\)/g,
      '',
    );
  },
};

/**
 * Node 25+ defines its own `localStorage` global (undefined without a storage file), which hides
 * jsdom's in the tests. Older Node versions may not know the flag, so pass it only where needed.
 */
const testExecArgv =
  Number(process.versions.node.split('.')[0]) >= 25 ? ['--no-experimental-webstorage'] : [];

export default defineConfig({
  plugins: [react(), katexWoff2Only],
  server: { port: 5173, strictPort: true },
  test: {
    include: ['test/**/*.test.{ts,tsx}', 'src/**/*.test.{ts,tsx}'],
    execArgv: testExecArgv,
    // Tests that mount the app take up to 1.5 s alone and several times that when other suites run
    // on the same machine, too close to the 5 s default. Files with heavier tests set more.
    testTimeout: 30_000,
  },
});
