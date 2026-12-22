import { useMemo } from 'react';
import { commitWeightEdits } from '../../canvas/weightEdit.js';
import { useStore } from '../../state/store.js';
import { atLessonStart, resetLesson } from '../session.js';
import { endOpenEdit } from './openEdit.js';
import styles from './kit.module.css';

/**
 * Props of `EditButtons`. All three show; pass `false` to leave one out.
 *
 * @example { redo: false }
 */
export type EditButtonsProps = {
  undo?: boolean;
  redo?: boolean;
  reset?: boolean;
};

/**
 * On-screen Undo, Redo and Reset, for a lesson page that has no keyboard. Undo and redo are the
 * app's (Ctrl/Cmd+Z does the same) and never go back past the opening of the lesson.
 *
 * Reset puts the lesson back as it opened: the parameters at their start values and the model as
 * the file has it (a deleted wire comes back, a `Swap` returns). It is one undo step, so Undo after
 * a tap by mistake gives the student's work back. What a `LossCurve` with `exploredOnly` has
 * painted stays, unless Reset changes the wiring or the loss: then the curve starts afresh, and
 * Undo does not bring the paint back.
 *
 * Pressing a button first ends a drag or arrow keys still open on a slider or the canvas, as its
 * own step. A button with nothing to do is marked disabled but keeps the keyboard's focus.
 *
 * @example <EditButtons />
 */
export function EditButtons({ undo = true, redo = true, reset = true }: EditButtonsProps) {
  const canUndo = useStore((s) => s.canUndo);
  const canRedo = useStore((s) => s.canRedo);
  const graph = useStore((s) => s.graph);
  const host = useStore((s) => s.host);
  const atStart = useMemo(() => atLessonStart(graph, host), [graph, host]);

  const button = (name: string, text: string, enabled: boolean, act: () => void) => (
    <button
      type="button"
      className={styles.editButton}
      data-testid={`lesson-${name.toLowerCase()}`}
      aria-label={name}
      title={name}
      // Not `disabled`: that would drop the keyboard's focus from under the student.
      aria-disabled={!enabled}
      onClick={() => {
        if (!enabled) return;
        endOpenEdit(); // a slider's drag or keys: its own undo step
        commitWeightEdits(); // and a drag on the model canvas
        act();
      }}
    >
      {name === 'Reset' ? text : <span className={styles.editArrow}>{text}</span>}
    </button>
  );

  return (
    <div className={styles.editButtons} role="group" aria-label="History">
      {/* Not at the start with an empty history: a drag is open, and Undo takes it back. */}
      {undo && button('Undo', '↶', canUndo || !atStart, () => useStore.getState().undo())}
      {redo && button('Redo', '↷', canRedo, () => useStore.getState().redo())}
      {reset && button('Reset', 'Reset', !atStart, resetLesson)}
    </div>
  );
}
