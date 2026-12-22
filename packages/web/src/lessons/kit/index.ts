/**
 * The lesson kit: everything a lesson may import besides React and its own folder. Lessons import
 * this file only (`../kit`), so the app's internals can change without breaking them.
 */
export { defineLesson, type LessonAnswer, type LessonDefinition } from './defineLesson.js';
export { Split, Stack, type LayoutProps } from './Layout.js';
export { Dial, type DialProps } from './Dial.js';
export { Loss, type LossProps } from './Loss.js';
export { LossCurve, type LossCurveProps } from './LossCurve.js';
export { Examples, type ExamplesProps } from './Examples.js';
export { NumberLine, type NumberLineProps } from './NumberLine.js';
export { ModelCanvas } from './ModelCanvas.js';
export { Swap, type SwapOption, type SwapProps } from './Swap.js';
export { EditButtons, type EditButtonsProps } from './EditButtons.js';
export { useLoss, useParam } from './hooks.js';
