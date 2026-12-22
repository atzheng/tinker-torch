/**
 * The lesson kit: everything a lesson may import besides React and its own folder. Lessons import
 * this file only (`../kit`), so the app's internals can change without breaking them.
 */
export { defineLesson, type LessonAnswer, type LessonDefinition } from './defineLesson.js';
export { Split, Stack, type LayoutProps } from './Layout.js';
