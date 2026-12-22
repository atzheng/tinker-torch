/** What every slider of one parameter shares (`Dial`, `NumberLine`): its name and its hand edits. */
import {
  useEffect,
  useRef,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { beginWeightEdit, WEIGHT_LIMIT, type WeightEdit } from '../../canvas/weightEdit.js';
import { startDrag } from '../../gestures/drag.js';
import { useNodeName } from '../../state/nodeNames.js';
import { useStore } from '../../state/store.js';
import { useLessonStore } from '../session.js';
import { claimOpenEdit, endOpenEdit } from './openEdit.js';
import { snapToStep, stepValue } from './values.js';

/** How long after the last arrow key is released the keyboard's changes become one undo step. */
export const KEY_IDLE_MS = 600;

type Kind = 'bias' | 'scalew';

/** The sentence for a slider whose ends a hand edit cannot reach, else null. */
export function limitProblem(part: string, min: number, max: number): string | null {
  return min >= -WEIGHT_LIMIT && max <= WEIGHT_LIMIT
    ? null
    : `A ${part}'s min and max must lie between -${WEIGHT_LIMIT} and ${WEIGHT_LIMIT}.`;
}

/** The parameter's name: `symbol` as `$...$` or plain text to show, `text` for `aria-label`. */
export function useKitName(param: string, kind: Kind): { symbol: string; text: string } {
  const name = useNodeName(param);
  return {
    symbol:
      name?.symbol !== undefined
        ? `$${name.symbol}$`
        : (name?.title ?? (kind === 'bias' ? '$b$' : '$w$')),
    text: name?.text ?? (kind === 'bias' ? 'bias' : 'weight'),
  };
}

type Open = {
  edit: WeightEdit;
  source: 'drag' | 'key';
  /** Listeners, timers and the pointer capture to drop when the edit ends. */
  cleanup: (() => void)[];
  /** The newest dragged value, written once per animation frame. */
  pending: number | null;
  frame: number | null;
  timer: number | null;
};

const isTextField = (t: EventTarget | null): boolean =>
  t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA)$/.test(t.tagName));

/**
 * The pointer and keyboard handlers of a horizontal slider. `fraction` says where a client x lies
 * along the axis (0 at `min`, 1 at `max`). One drag is one undo step; see `Dial` for the rules.
 */
export function useSliderEdit({
  param,
  kind,
  min,
  max,
  step,
  value,
  fraction,
}: {
  param: string;
  kind: Kind;
  min: number;
  max: number;
  step: number;
  value: number | undefined;
  fraction: (clientX: number) => number;
}) {
  const ready = useStore((s) => s.canTrain && !s.running && !s.diverged) && value !== undefined;
  const open = useRef<Open | null>(null);

  /** Ends the edit in progress, if any: kept as one undo step, or put back. */
  const finish = useRef((keep: boolean) => {
    const o = open.current;
    if (!o) return;
    open.current = null;
    if (o.frame !== null) cancelAnimationFrame(o.frame);
    if (o.timer !== null) clearTimeout(o.timer);
    for (const f of o.cleanup) f();
    if (keep) {
      if (o.pending !== null) o.edit.set(o.pending, true);
      o.edit.commit();
    } else o.edit.cancel();
  }).current;

  const begin = (source: Open['source']): Open | null => {
    endOpenEdit(); // another slider's, or this one's keys: its own undo step
    const edit = beginWeightEdit({ kind, node: param });
    if (!edit) return null;
    const o: Open = { edit, source, cleanup: [], pending: null, frame: null, timer: null };
    // Before the page's own Ctrl/Cmd+Z: what is being changed becomes a step, which it then undoes.
    const onKey = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && (k === 'z' || k === 'y') && !isTextField(e.target)) {
        finish(true);
      }
    };
    window.addEventListener('keydown', onKey, true);
    o.cleanup.push(() => window.removeEventListener('keydown', onKey, true));
    open.current = o;
    o.cleanup.push(claimOpenEdit(() => finish(true)));
    return o;
  };

  // Leaving the slider (unmount, another lesson) never leaves an edit open: a drag is taken back,
  // keys already pressed are kept. The lesson store changes before the app's work comes back.
  useEffect(() => {
    const leave = () => finish(open.current?.source === 'key');
    const unsubscribe = useLessonStore.subscribe(leave);
    return () => {
      unsubscribe();
      leave();
    };
  }, [finish]);

  const at = (clientX: number): number =>
    snapToStep(min + fraction(clientX) * (max - min), min, max, step);

  const onPointerDown = (e: ReactPointerEvent<Element>) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (!ready || open.current?.source === 'drag') return;
    const o = begin('drag');
    if (!o) return;
    o.edit.set(at(e.clientX));
    const move = (x: number) => {
      if (open.current !== o) return;
      o.pending = at(x);
      o.frame ??= requestAnimationFrame(() => {
        o.frame = null;
        if (o.pending !== null) o.edit.set(o.pending, true);
        o.pending = null;
      });
    };
    const release = (x: number) => {
      if (open.current !== o) return;
      o.pending = at(x);
      finish(true);
    };
    const abandon = startDrag(
      e,
      {
        onMove: (p) => move(p.x),
        onEnd: (p) => release(p.x),
        onTap: (p) => release(p.x),
        onCancel: () => {
          if (open.current === o) finish(false);
        },
      },
      { slop: 0 },
    );
    o.cleanup.push(abandon);
  };

  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const steps: Record<string, number> = {
      ArrowRight: 1,
      ArrowUp: 1,
      ArrowLeft: -1,
      ArrowDown: -1,
      PageUp: 10,
      PageDown: -10,
      Home: -Infinity,
      End: Infinity,
    };
    const n = steps[e.key];
    if (n === undefined) return;
    e.preventDefault();
    if (!ready || open.current?.source === 'drag') return;
    const o = open.current ?? begin('key');
    if (!o) return;
    if (o.timer !== null) clearTimeout(o.timer);
    o.timer = null;
    const layer = useStore.getState().host?.[param];
    const now = (kind === 'bias' ? layer?.b : layer?.W)?.[0] ?? min;
    const next = Number.isFinite(n) ? stepValue(now, n, min, max, step) : n < 0 ? min : max;
    // An arrow walks to the next value; Home, End and the Page keys jump.
    o.edit.set(next, Math.abs(n) === 1);
  };

  const onKeyUp = () => {
    const o = open.current;
    if (o?.source !== 'key') return;
    if (o.timer !== null) clearTimeout(o.timer);
    o.timer = window.setTimeout(() => finish(true), KEY_IDLE_MS);
  };

  const onBlur = () => {
    if (open.current?.source === 'key') finish(true);
  };

  return { ready, handlers: { onPointerDown, onKeyDown, onKeyUp, onBlur } };
}
