import type { ComponentType } from 'react';

/**
 * What a student should end up with, read by the lesson check command: either one parameter (the
 * node id of a Weight or Bias) near a value, or the training loss at a value.
 *
 * @example { param: 'bias', value: 0.3, tol: 0.005 }
 */
export type LessonAnswer =
  { param: string; value: number; tol: number } | { loss: number; tol: number };

/**
 * A lesson: its address, name, model and page.
 *
 * @example { slug: 'l1-dial', title: 'Best prediction', model, view: View }
 */
export type LessonDefinition = {
  /** The folder name under `lessons/`; the lesson opens at `#/lesson/<slug>`. */
  slug: string;
  /** Plain text name of the lesson (the accessible name of the page). */
  title: string;
  /** A preset file as a JSON object (CONTRACTS.md section 12), loaded as bundled presets are. */
  model: object;
  /** The whole page. */
  view: ComponentType;
  answer?: LessonAnswer;
};

/** Lower case letters, digits and hyphens; a leading `_` marks a lesson for development only. */
const SLUG = /^_?[a-z0-9]+(-[a-z0-9]+)*$/;

/**
 * Declares a lesson; `lessons/<slug>/index.tsx` has it as its default export.
 *
 * @example export default defineLesson({ slug: 'l1-dial', title: 'Best prediction', model, view: View });
 */
export function defineLesson(lesson: LessonDefinition): LessonDefinition {
  if (!SLUG.test(lesson.slug)) throw new Error(`"${lesson.slug}" is not a lesson slug.`);
  return lesson;
}
