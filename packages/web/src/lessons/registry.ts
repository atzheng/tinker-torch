/**
 * The lessons: every `lessons/<slug>/index.tsx`, each its own chunk, loaded when its route opens.
 * Adding a folder is enough. Folders starting with `_` are for development and tests: they are in
 * the dev server and in tests, and in a build only with `VITE_TEST_LESSONS=1`.
 */
import type { LessonDefinition } from './kit/index.js';

export type LessonLoader = () => Promise<{ default: LessonDefinition }>;

type Modules = Record<string, LessonLoader>;

const published = import.meta.glob<{ default: LessonDefinition }>([
  './*/index.tsx',
  '!./kit/**',
  '!./_*/**',
]) as Modules;

const development: Modules =
  import.meta.env.DEV || import.meta.env.VITE_TEST_LESSONS
    ? (import.meta.glob<{ default: LessonDefinition }>('./_*/index.tsx') as Modules)
    : {};

const modules: Modules = { ...published, ...development };

/** The loader of a lesson, or null when there is no lesson of that name. */
export function lessonLoader(slug: string): LessonLoader | null {
  const path = `./${slug}/index.tsx`;
  return Object.prototype.hasOwnProperty.call(modules, path)
    ? (modules[path] as LessonLoader)
    : null;
}

export function lessonSlugs(): string[] {
  return Object.keys(modules).map((p) => p.split('/')[1] as string);
}
