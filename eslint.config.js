import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import lessonImports from './tools/eslint/lesson-imports.js';

export default tseslint.config(
  {
    ignores: [
      '**/dist/**',
      '**/coverage/**',
      '**/.wrangler/**',
      '.beads/**',
      '.claude/**',
      '**/node_modules/**',
    ],
  },
  js.configs.recommended,
  tseslint.configs.strict,
  {
    // Throwaway spike code (tinker-e1h.1): indexing jax-js arrays and tuples is clearer with `!`.
    files: ['packages/engine/spike/**'],
    rules: {
      '@typescript-eslint/no-non-null-assertion': 'off',
      '@typescript-eslint/no-this-alias': 'off',
    },
  },
  {
    rules: {
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
    },
  },
  {
    // Lessons see only react, their own folder and the kit (CONTRACTS.md section 12).
    files: ['packages/web/src/lessons/*/**/*.{ts,tsx,mts,cts,js,jsx,mjs,cjs}'],
    ignores: ['packages/web/src/lessons/kit/**', '**/*.test.{ts,tsx,js,jsx}'],
    plugins: { tinker: { rules: { 'lesson-imports': lessonImports } } },
    rules: { 'tinker/lesson-imports': 'error' },
  },
);
