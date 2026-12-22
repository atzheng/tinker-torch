import { useRef } from 'react';
import { TexText } from '../../tex/Tex.js';
import { useParamInfo } from './hooks.js';
import { Problem } from './Problem.js';
import { limitProblem, useKitName, useSliderEdit } from './useSliderEdit.js';
import { defaultStep, showValue } from './values.js';
import styles from './kit.module.css';

export { KEY_IDLE_MS } from './useSliderEdit.js';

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
 * `min`..`max`. `min` and `max` must lie between -100 and 100, the limit of hand edits; else the
 * Dial shows one sentence instead.
 *
 * @example <Dial param="bias" min={0} max={1} step={0.01} />
 */
export function Dial(props: DialProps) {
  const { param, min, max } = props;
  const info = useParamInfo(param);
  if (!(max > min) || (props.step !== undefined && !(props.step > 0))) {
    return <Problem text="A Dial needs min below max and a positive step." />;
  }
  const outside = limitProblem('Dial', min, max);
  if (outside) return <Problem text={outside} />;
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
  const name = useKitName(param, kind);
  const rail = useRef<HTMLDivElement>(null);
  const { ready, handlers } = useSliderEdit({
    param,
    kind,
    min,
    max,
    step,
    value,
    fraction: (clientX) => {
      const r = rail.current?.getBoundingClientRect();
      return r && r.width > 0 ? (clientX - r.left) / r.width : 0;
    },
  });

  const shown = value === undefined ? '…' : showValue(value, step);
  const frac = value === undefined ? 0 : Math.min(1, Math.max(0, (value - min) / (max - min)));
  return (
    <div className={styles.dial} data-testid="dial" data-param={param}>
      <div className={styles.dialHead}>
        <span className={styles.dialName}>
          <TexText>{name.symbol}</TexText>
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
        aria-label={name.text}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={
          value === undefined ? min : Number(showValue(Math.min(max, Math.max(min, value)), step))
        }
        aria-valuetext={shown}
        aria-disabled={!ready}
        data-testid="dial-track"
        {...handlers}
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
