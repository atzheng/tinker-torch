// The lesson kit read without a browser (the lesson check command does this) and its route.
import { beforeAll, expect, test } from 'vitest';
import { parseFile } from '@tinker/core';
import { lessonLoader, lessonSlugs } from '../src/lessons/registry.js';
import { formatRoute, parseRoute } from '../src/routes/lectureRoute.js';
import { hashSkipsPreset } from '../src/routes/useRoute.js';

test('parses lesson routes; an unknown or odd slug is still a lesson route', () => {
  expect(parseRoute('#/lesson/l1-dial')).toEqual({ kind: 'lesson', slug: 'l1-dial' });
  expect(parseRoute('#/lesson/l1-dial/')).toEqual({ kind: 'lesson', slug: 'l1-dial' });
  for (const [hash, slug] of [
    ['#/lesson', ''],
    ['#/lesson/', ''],
    ['#/lesson/No/Such', 'No/Such'],
  ] as const)
    expect(parseRoute(hash), hash).toEqual({ kind: 'lesson', slug });
  expect(parseRoute('#/lessons')).toEqual({ kind: 'free' });
  expect(formatRoute({ kind: 'lesson', slug: '_test' })).toBe('#/lesson/_test');
});

test('stage and lesson routes skip ?preset=, share links and the landing page do not change', () => {
  expect(hashSkipsPreset('#/lesson/_test')).toBe(true);
  expect(hashSkipsPreset('#/lecture1/stage2')).toBe(true);
  for (const h of ['', '#/', '#x=1.abc', '#/lectures']) expect(hashSkipsPreset(h), h).toBe(false);
});

// Loading every lesson's modules is nearly all of the next test's time (it imports the whole kit),
// so it has its own limit.
beforeAll(async () => {
  await Promise.all(lessonSlugs().map((slug) => lessonLoader(slug)?.()));
}, 60_000);

test('slug, model and answer of every lesson can be read in Node', async () => {
  expect(lessonSlugs()).toContain('_test');
  expect(lessonLoader('nope')).toBeNull();
  expect(lessonLoader('__proto__')).toBeNull();
  for (const slug of lessonSlugs()) {
    const loader = lessonLoader(slug);
    if (!loader) throw new Error(slug);
    const lesson = (await loader()).default;
    expect(lesson.slug).toBe(slug);
    expect(parseFile(lesson.model).ok).toBe(true);
    if (slug === '_test') expect(lesson.answer).toEqual({ param: 'bias', value: 0.3, tol: 0.005 });
  }
});
