import {
  useEffect,
  useRef,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { beginWeightEdit, type WeightEdit } from '../../canvas/weightEdit.js';
import { startDrag } from '../../gestures/drag.js';
import { useNodeName } from '../../state/nodeNames.js';
import { useStore } from '../../state/store.js';
import { TexText } from '../../tex/Tex.js';
import { useLessonStore } from '../session.js';
import { useParamInfo } from './hooks.js';
import { claimOpenEdit, endOpenEdit } from './openEdit.js';
import { Problem } from './Problem.js';
import { defaultStep, showValue, snapToStep, stepValue } from './values.js';
import styles from './kit.module.css';

/** How long after the last arrow key is released the keyboard's changes become one undo step. */
export const KEY_IDLE_MS = 600;

/**
 * Props of `Dial`.
 *
 * @example { param: 'bias', min: 0, max: 1 }
 */
export type DialProps = {
  /** The node id of a Weight or Bias piece in the lesson's model. */
  param: string;
  min: number;
  max: number;
  /** Default: a 1, 2 or 5 step of about a hundredth of the range. */
  step?: number;
};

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
 * A slider for one parameter, with its name (the lesson's symbol or title) and value. Drag or tap
 * it, or focus it and use the arrow keys (PageUp and PageDown: ten steps; Home and End: the ends).
 *
 * Undo: one drag is one undo step. Arrow keys pressed or held within 600 ms of each other are one
 * step, which is closed earlier by leaving the dial or by Ctrl/Cmd+Z (that then undoes it). Only
 * one dial edit is open on the page: starting another (a second dial, or a second finger) ends
 * the first and keeps it as its own step; the first finger then does nothing.
 *
 * A value set elsewhere (undo, Reset) moves the dial, which shows the true number even outside
 * `min`..`max`. Values are kept within -100 to 100.
 *
 * @example <Dial param="bias" min={0} max={1} step={0.01} />
 */
export function Dial(props: DialProps) {
  const { param, min, max } = props;
  const info = useParamInfo(param);
  if (!(max > min) || (props.step !== undefined && !(props.step > 0))) {
    return <Problem text="A Dial needs min below max and a positive step." />;
  }
  if (info.problem) return <Problem text={info.problem} />;
  return (
    <Slider
      key={param}
      param={param}
      min={min}
      max={max}
      step={props.step ?? defaultStep(min, max)}
      kind={info.kind}
      value={info.value}
    />
  );
}

function Slider({
  param,
  min,
  max,
  step,
  kind,
  value,
}: Required<DialProps> & { kind: 'bias' | 'scalew'; value: number | undefined }) {
  const name = useNodeName(param);
  const ready = useStore((s) => s.canTrain && !s.running && !s.diverged) && value !== undefined;
  const open = useRef<Open | null>(null);
  const rail = useRef<HTMLDivElement>(null);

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
    endOpenEdit(); // another dial's, or this one's keys: its own undo step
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

  // Leaving the dial (unmount, another lesson) never leaves an edit open: a drag is taken back,
  // keys already pressed are kept. The lesson store changes before the app's work comes back.
  useEffect(() => {
    const leave = () => finish(open.current?.source === 'key');
    const unsubscribe = useLessonStore.subscribe(leave);
    return () => {
      unsubscribe();
      leave();
    };
  }, [finish]);

  const at = (clientX: number): number => {
    const r = rail.current?.getBoundingClientRect();
    const f = r && r.width > 0 ? (clientX - r.left) / r.width : 0;
    return snapToStep(min + f * (max - min), min, max, step);
  };

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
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

  const shown = value === undefined ? '…' : showValue(value, step);
  const frac = value === undefined ? 0 : Math.min(1, Math.max(0, (value - min) / (max - min)));
  const symbol =
    name?.symbol !== undefined
      ? `$${name.symbol}$`
      : (name?.title ?? (kind === 'bias' ? '$b$' : '$w$'));
  return (
    <div className={styles.dial} data-testid="dial" data-param={param}>
      <div className={styles.dialHead}>
        <span className={styles.dialName}>
          <TexText>{symbol}</TexText>
        </span>
        <span aria-hidden="true">=</span>
        <span className={styles.dialValue} data-testid="dial-value">
          {shown}
        </span>
      </div>
      <div
        className={styles.track}
        role="slider"
        tabIndex={0}
        aria-label={name?.text ?? (kind === 'bias' ? 'bias' : 'weight')}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={
          value === undefined ? min : Number(showValue(Math.min(max, Math.max(min, value)), step))
        }
        aria-valuetext={shown}
        aria-disabled={!ready}
        data-testid="dial-track"
        onPointerDown={onPointerDown}
        onKeyDown={onKeyDown}
        onKeyUp={onKeyUp}
        onBlur={() => {
          if (open.current?.source === 'key') finish(true);
        }}
      >
        <div className={styles.rail} ref={rail}>
          <div className={styles.thumb} style={{ left: `${frac * 100}%` }} />
        </div>
      </div>
      <div className={styles.ends} aria-hidden="true">
        <span>{showValue(min, step)}</span>
        <span>{showValue(max, step)}</span>
      </div>
    </div>
  );
}
