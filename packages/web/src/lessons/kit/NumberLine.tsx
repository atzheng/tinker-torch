import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { niceTicks } from '../../plot/axes.js';
import { predictionChain } from '../../plot/histogramPure.js';
import { axisLabel } from '../../state/names.js';
import { plainMixed } from '../../state/nodeNames.js';
import { useStore } from '../../state/store.js';
import { TexText } from '../../tex/Tex.js';
import { useParamInfo } from './hooks.js';
import { arcFlattening, placeDots } from './numberLineLayout.js';
import { Problem } from './Problem.js';
import { limitProblem, useKitName, useSliderEdit } from './useSliderEdit.js';
import { cleanFloat, decimalsOf, defaultStep, showValue } from './values.js';
import styles from './NumberLine.module.css';

/**
 * Props of `NumberLine`.
 *
 * @example { param: 'bias', min: 15, max: 55, step: 0.1, misses: true }
 */
export type NumberLineProps = {
  /** The node id of the Bias piece that is the model's prediction. */
  param: string;
  /**
   * The ends of the axis, between -100 and 100 (the limit of hand edits). Every target value must
   * lie between them.
   */
  min: number;
  max: number;
  /** Default: a 1, 2 or 5 step of about a hundredth of the range. */
  step?: number;
  /**
   * Draw each example's miss. `true`: a line from its dot to the prediction, as long as the miss
   * (right for absolute and for squared error). `'arcs'`: also an arc over it whose area grows
   * with the miss squared, for squared error.
   */
  misses?: boolean | 'arcs';
  /** Heading, with `$...$` for maths. */
  title?: string;
  /** The axis label, with units. Default: the target's name. */
  label?: string;
};

/**
 * The target of every training example as a dot on a number line, with the model's prediction as
 * a vertical line that can be dragged. Needs a model whose prediction is one Bias, and a number
 * as the target. Fills its cell.
 *
 * Drag or tap anywhere in the plot, or focus it and use the arrow keys (PageUp and PageDown: ten
 * steps; Home and End: the ends). Undo works as on a `Dial`: one drag is one step.
 *
 * @example <NumberLine param="bias" min={15} max={55} step={0.1} misses label="Minutes" />
 */
export function NumberLine(props: NumberLineProps) {
  const { param, min, max } = props;
  const info = useParamInfo(param);
  const graph = useStore((s) => s.graph);
  const dataset = useStore((s) => s.dataset);
  const direct = useMemo(() => {
    const [pred, more] = graph.predictions;
    if (pred === undefined || more !== undefined) return false;
    const found = predictionChain(graph, pred.split('.')[0] ?? pred).param;
    return found?.node === param && !found.sigmoid;
  }, [graph, param]);
  if (!(max > min) || (props.step !== undefined && !(props.step > 0))) {
    return <Problem text="A NumberLine needs min below max and a positive step." />;
  }
  const outside = limitProblem('NumberLine', min, max);
  if (outside) return <Problem text={outside} />;
  if (info.problem) return <Problem text={info.problem} />;
  if (!direct) {
    return (
      <Problem
        text={`A NumberLine needs the model's prediction to be the Bias piece "${param}".`}
      />
    );
  }
  if (dataset.info.kind !== 'regression') {
    return <Problem text="A NumberLine needs a target that is a number, not a class." />;
  }
  // Stored as float32: a target of 0.1 is not above a max of 0.1.
  const lo = cleanFloat(min);
  const hi = cleanFloat(max);
  if (dataset.yTrain.some((y) => cleanFloat(y) < lo || cleanFloat(y) > hi)) {
    return <Problem text="A NumberLine's min and max must contain every target value." />;
  }
  return (
    <Line
      key={param}
      {...props}
      step={props.step ?? defaultStep(min, max)}
      value={info.value}
      values={dataset.yTrain}
      heldOut={dataset.yVal.length}
      label={
        props.label ?? (dataset.info.targetName ? axisLabel(dataset.info.targetName) : undefined)
      }
    />
  );
}

/** Least space left and right of the axis, and the space above and below it. */
const SIDE = 34;
const TOP = 21;
const BOTTOM = 20;
/** Rows of this height and up have room for a number. */
const NUMBER_GAP = 11;
const NUMBERS_UP_TO = 60;
/** A little over the width of one character of a number or tick label. */
const CHAR_W = 7;
/** From a dot's centre to its number, at the largest radius. */
const NUMBER_OFFSET = 10;

/** Round ticks with as many decimals as their spacing needs, few enough not to run together. */
function axisTicks(min: number, max: number, width: number): { at: number; text: string }[] {
  for (let count = Math.min(10, Math.floor(width / 60)); ; count--) {
    const at = niceTicks(min, max, Math.max(1, count));
    const [a, b] = at;
    const d = a === undefined || b === undefined ? undefined : decimalsOf(cleanFloat(b - a));
    const ticks = at.map((t) => ({
      at: t,
      text: d === undefined ? String(cleanFloat(t)) : t.toFixed(d),
    }));
    const widest = Math.max(0, ...ticks.map((t) => t.text.length)) * CHAR_W + 8;
    if (count <= 1 || widest * ticks.length <= width) return ticks;
  }
}

function Line({
  param,
  min,
  max,
  step,
  value,
  values,
  heldOut,
  misses = false,
  title,
  label,
}: NumberLineProps & {
  step: number;
  value: number | undefined;
  values: Float32Array;
  /** Rows held out for validation: not drawn. */
  heldOut: number;
}) {
  const name = useKitName(param, 'bias');
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 600, h: 240 });
  const valuesId = useId();
  const macros = useStore((s) => s.preset?.macros);
  // Wide enough for the number beside a dot at either end.
  let side = SIDE;
  if (values.length <= NUMBERS_UP_TO) {
    for (const v of values) {
      side = Math.max(side, NUMBER_OFFSET + String(cleanFloat(v)).length * CHAR_W);
    }
  }

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (r && r.width > 0 && r.height > 0) setSize({ w: r.width, h: r.height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const { ready, handlers } = useSliderEdit({
    param,
    kind: 'bias',
    min,
    max,
    step,
    value,
    fraction: (clientX) => {
      const r = box.current?.getBoundingClientRect();
      return r && r.width > 2 * side ? (clientX - r.left - side) / (r.width - 2 * side) : 0;
    },
  });

  const { w, h } = size;
  const axisWidth = Math.max(1, w - 2 * side);
  const xOf = (v: number) => side + ((v - min) / (max - min)) * axisWidth;
  const base = Math.max(TOP + 1, h - BOTTOM);
  const height = base - TOP;
  // Arcs stand on the rows, so the rows keep to the lower part and leave the upper to the arcs.
  const rows = misses === 'arcs' ? height * 0.6 : height;
  const layout = placeDots(values, xOf, rows);
  let widest = 0;
  for (const v of values) widest = Math.max(widest, xOf(v) - xOf(min), xOf(max) - xOf(v));
  const flat = arcFlattening(widest, height - rows);

  const shown = value === undefined ? '…' : showValue(value, step);
  const prediction = value === undefined ? undefined : cleanFloat(value);
  const inside = prediction !== undefined && prediction >= min && prediction <= max;
  const px = prediction === undefined ? undefined : xOf(Math.min(max, Math.max(min, prediction)));
  const numbers = layout.lanes && layout.gap >= NUMBER_GAP && values.length <= NUMBERS_UP_TO;
  const ticks = axisTicks(min, max, axisWidth);

  return (
    <div className={styles.line} data-testid="numberline" data-param={param}>
      <div className={styles.head}>
        {title !== undefined && (
          <span className={styles.title}>
            <TexText>{title}</TexText>
          </span>
        )}
        <span className={styles.readout}>
          <TexText>{name.symbol}</TexText>
          <span aria-hidden="true"> = </span>
          <span className={styles.value} data-testid="numberline-value">
            {shown}
          </span>
        </span>
      </div>
      <div
        className={styles.plot}
        ref={box}
        role="slider"
        tabIndex={0}
        aria-label={name.text}
        aria-describedby={valuesId}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={
          value === undefined ? min : Number(showValue(Math.min(max, Math.max(min, value)), step))
        }
        aria-valuetext={label === undefined ? shown : `${shown}, ${plainMixed(label, macros)}`}
        aria-disabled={!ready}
        data-testid="numberline-slider"
        data-slider=""
        {...handlers}
      >
        <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
          <line className={styles.axis} x1={side} x2={w - side} y1={base} y2={base} />
          {ticks.map(({ at: t, text }) => (
            <g key={t}>
              <line className={styles.axis} x1={xOf(t)} x2={xOf(t)} y1={base} y2={base + 4} />
              <text className={styles.tick} x={xOf(t)} y={base + 15}>
                {text}
              </text>
            </g>
          ))}
          {misses !== false &&
            inside &&
            px !== undefined &&
            layout.dots.map((d) => {
              const x = xOf(d.value);
              const y = base - d.up;
              const r = Math.abs(px - x) / 2;
              return (
                <g key={d.i} data-testid="numberline-miss" data-miss={d.value - prediction}>
                  {misses === 'arcs' && r > 0 && (
                    <path
                      className={layout.lanes ? styles.arc : styles.arcFaint}
                      d={`M ${Math.min(x, px)} ${y} A ${r} ${r * flat} 0 0 1 ${Math.max(x, px)} ${y} Z`}
                    />
                  )}
                  <line
                    className={layout.lanes ? styles.miss : styles.missFaint}
                    x1={x}
                    x2={px}
                    y1={y}
                    y2={y}
                  />
                </g>
              );
            })}
          {layout.dots.map((d) => {
            const x = xOf(d.value);
            // The number goes on the far side from the prediction, clear of the miss.
            const left = px !== undefined && x <= px;
            return (
              <g key={d.i}>
                <circle
                  className={styles.dot}
                  data-testid="numberline-dot"
                  data-value={d.value}
                  cx={x}
                  cy={base - d.up}
                  r={layout.radius}
                />
                {numbers && (
                  <text
                    className={left ? `${styles.num} ${styles.left}` : styles.num}
                    data-testid="numberline-number"
                    x={x + (left ? -1 : 1) * (layout.radius + 3)}
                    y={base - d.up}
                  >
                    {String(cleanFloat(d.value))}
                  </text>
                )}
              </g>
            );
          })}
          {px !== undefined && (
            <g className={inside ? undefined : styles.outside} data-testid="numberline-prediction">
              <line className={styles.pred} x1={px} x2={px} y1={10} y2={base} />
              <circle className={styles.handle} cx={px} cy={11} r={9} />
            </g>
          )}
        </svg>
      </div>
      <span id={valuesId} className={styles.hidden}>
        {Array.from(values, (v) => cleanFloat(v))
          .sort((a, b) => a - b)
          .join(', ')}
      </span>
      {label !== undefined && (
        <div className={styles.label} data-testid="numberline-label">
          <TexText>{label}</TexText>
        </div>
      )}
      {heldOut > 0 && (
        <div className={styles.label} data-testid="numberline-held-out">
          {heldOut} validation {heldOut === 1 ? 'row' : 'rows'} not shown
        </div>
      )}
    </div>
  );
}
