import { useEffect, useMemo, useRef, type ReactNode } from 'react';
import { onStroke } from '../canvas/weightEdit.js';
import { linearScale, niceTicks, type Scale } from '../plot/axes.js';
import { usePlotCanvas, type DrawFn } from '../plot/canvas.js';
import type { PlotColors } from '../plot/color.js';
import { AxisLabels } from '../plot/AxisLabels.js';
import { MARGINS, drawAxes, drawLegend } from '../plot/draw.js';
import {
  addPiece,
  type CurveParam,
  formatSlope,
  nextAxisRange,
  paintPieces,
  type Pieces,
  stableYRange,
  sweepValues,
  tangent,
  visit,
  yRange,
  type Visited,
} from '../plot/lossCurve1d.js';
import type { Explored } from '../state/explored.js';
import { useStore } from '../state/store.js';
import { plainMixed } from '../state/nodeNames.js';
import styles from './Results.module.css';
import own from './LossCurve1D.module.css';

type Track = {
  host: object | null;
  key: string;
  runKey: unknown;
  step: number;
  visited: Visited | null;
  range: [number, number] | null;
  /** What has been painted (a lesson's explored curve). */
  pieces: Pieces;
};

type Data = { now: number; slope: number | null; y: { lo: number; hi: number } };

function drawTangent(
  ctx: CanvasRenderingContext2D,
  c: PlotColors,
  xs: Scale,
  ys: Scale,
  range: [number, number],
  data: Data,
  cur: number,
): void {
  if (data.slope === null) return;
  const seg = tangent(cur, data.now, data.slope, (range[1] - range[0]) / 5);
  if (!seg) return;
  ctx.strokeStyle = c.val;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(xs.px(seg.x1), ys.px(seg.y1));
  ctx.lineTo(xs.px(seg.x2), ys.px(seg.y2));
  ctx.stroke();
}

function drawCircle(
  ctx: CanvasRenderingContext2D,
  c: PlotColors,
  x: number,
  y: number,
  filled: boolean,
): void {
  ctx.fillStyle = filled ? c.val : c.bg;
  ctx.strokeStyle = filled ? c.bg : c.val;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(x, y, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

/**
 * The dot of a stable plot, which stays inside it: a value off the axis sits at the nearer edge,
 * and a loss above the axis (or infinite) is an open circle at the top.
 */
function drawDot(
  ctx: CanvasRenderingContext2D,
  c: PlotColors,
  xs: Scale,
  ys: Scale,
  range: [number, number],
  data: Data,
  cur: number,
  top: number,
): void {
  if (!Number.isFinite(cur)) return;
  const inside = cur >= range[0] && cur <= range[1];
  const x = xs.px(Math.min(range[1], Math.max(range[0], cur)));
  const onScale = Number.isFinite(data.now) && data.now <= data.y.hi;
  if (inside && onScale) drawTangent(ctx, c, xs, ys, range, data, cur);
  drawCircle(ctx, c, x, onScale ? ys.px(data.now) : top + 6, inside && onScale);
}

/** The drawing of the 1-D loss curve from its props: the app's panel and the kit's `LossCurve`. */
export function LossCurveView({
  param,
  hostKey,
  runKey,
  kept,
  title,
  lossName,
  xLabel,
  explored,
  tangent: tan,
  range: fixed,
  xAxis,
  stable = false,
  controls,
}: {
  param: CurveParam;
  /** The published parameters: a new one means the curve is read again. */
  hostKey: object;
  /** The visited values start afresh when this changes (or the parameter, or on a Reset). */
  runKey: unknown;
  /** The app's record of the visited values and range; it outlives the panel. */
  kept?: () => Explored | undefined;
  title: ReactNode;
  lossName: string;
  /** Text with `$...$` for the x axis. */
  xLabel: string;
  explored: boolean;
  tangent: boolean;
  /** A fixed axis; absent, the axis follows the values visited. */
  range?: [number, number] | undefined;
  /** Equal side margins and ticks of the caller's (a lesson's axis shared with a `NumberLine`). */
  xAxis?: { side: number; ticks: (width: number) => { at: number; text: string }[] } | undefined;
  /** A vertical axis that does not follow the dot (lessons); the dot then stays inside the plot. */
  stable?: boolean;
  controls?: ReactNode;
}) {
  const graph = useStore((s) => s.graph);
  const dataset = useStore((s) => s.dataset);
  const step = useStore((s) => s.step);
  const canTrain = useStore((s) => s.canTrain);
  const diverged = useStore((s) => s.diverged);
  const lossCurve = useStore((s) => s.lossCurve);
  const lossSlope = useStore((s) => s.lossSlope);
  const macros = useStore((s) => s.preset?.macros);
  const cur = param.value;

  // The visited interval and the range live in a ref and change once per published host (never per
  // redraw). A new axis (at once), a new `runKey` or a step counter that went back starts them afresh.
  const tr = useRef<Track>({
    host: null,
    key: '',
    runKey: null,
    step: 0,
    visited: null,
    range: null,
    pieces: [],
  });
  const t = tr.current;
  const [lo, hi] = fixed ?? [undefined, undefined];
  if (t.host !== hostKey || t.key !== param.key) {
    if (t.key !== param.key || t.runKey !== runKey || step < t.step) {
      t.visited = null;
      t.range = null;
      t.pieces = [];
    }
    t.host = hostKey;
    t.key = param.key;
    t.runKey = runKey;
    t.step = step;
    // A new value by itself is a point; `onStroke` joins the ones passed through.
    t.pieces = addPiece(t.pieces, cur, cur);
    const k = kept?.();
    if (k) {
      t.visited = k.visited;
      t.range = k.range;
    } else {
      t.visited = visit(t.visited, cur);
      if (t.visited) t.range = nextAxisRange(t.range, t.visited, cur);
    }
  }
  const { visited, pieces } = t;
  const node = param.axis.node;
  useEffect(
    () =>
      onStroke((id, from, to) => {
        if (id === node) tr.current.pieces = addPiece(tr.current.pieces, from, to);
      }),
    [node],
  );
  const range = useMemo<[number, number] | null>(
    () => (lo !== undefined && hi !== undefined ? [lo, hi] : t.range),
    [lo, hi, t.range],
  );

  // Evaluated once per published host (at most once per frame while running), not per redraw.
  const data = useMemo(() => {
    // The sweep gives NaN at a probability of exactly 0 or 1; the live loss of the same
    // parameters says what it is there (0 or Infinity).
    const atDot = (v: number | undefined): number =>
      v !== undefined && !Number.isNaN(v) ? v : (useStore.getState().liveLoss?.train ?? Number.NaN);
    if (!canTrain || !range || !visited) return null;
    if (stable) {
      // The whole range and the ends of the painted pieces, padded so the size rarely changes
      // (each new size is another trace).
      const grid = sweepValues(range, visited, false);
      const shown = (explored ? pieces : [range]).flatMap(([a, b]): Pieces => {
        const piece: [number, number] = [Math.max(a, range[0]), Math.min(b, range[1])];
        return piece[0] <= piece[1] ? [piece] : [];
      });
      const slots = 64 * Math.max(1, Math.ceil((2 * shown.length) / 64));
      const all = new Float32Array(grid.length + slots + 1).fill(range[0]);
      all.set(grid);
      all.set(shown.flat(), grid.length);
      all[grid.length + slots] = cur;
      const out = lossCurve(param.axis, all);
      if (!out) return null;
      const full = out.subarray(0, grid.length);
      const now = atDot(out[grid.length + slots]);
      const slope = tan ? lossSlope(param.axis) : null;
      const ends = out.subarray(grid.length, grid.length + slots);
      const painted = paintPieces(grid, full, shown, ends);
      return { ...painted, pieces: shown, now, slope, y: stableYRange(full) };
    }
    const values = sweepValues(range, visited, explored);
    const all = new Float32Array(values.length + 1);
    all.set(values);
    all[values.length] = cur; // the last entry is the loss at the dot
    const out = lossCurve(param.axis, all);
    if (!out) return null;
    const now = atDot(out[values.length]);
    const curve = out.subarray(0, values.length);
    const slope = tan ? lossSlope(param.axis) : null;
    return { values, curve, now, slope, y: yRange(curve, now), dots: [], pieces: [] };
    // `hostKey` stands for every change of the parameters; range and visited follow it
  }, [
    hostKey,
    param.key,
    explored,
    tan,
    canTrain,
    dataset,
    graph,
    lossCurve,
    lossSlope,
    stable,
    lo,
    hi,
  ]);

  const draw: DrawFn = (ctx, w, h, c) => {
    if (!range || !data) return;
    const m = xAxis ? { ...MARGINS, l: xAxis.side, r: xAxis.side } : MARGINS;
    const xs = linearScale(range[0], range[1], m.l, w - m.r);
    const ys = linearScale(data.y.lo, data.y.hi, h - m.b, m.t);
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l, m.t, w - m.l - m.r, h - m.t - m.b);
    ctx.clip();
    ctx.lineJoin = 'round';
    ctx.lineWidth = 2;
    ctx.strokeStyle = c.train;
    ctx.beginPath();
    let pen = false;
    data.values.forEach((v, i) => {
      const y = data.curve[i] ?? Number.NaN;
      if (!Number.isFinite(y)) {
        pen = false;
        return;
      }
      if (pen) ctx.lineTo(xs.px(v), ys.px(y));
      else ctx.moveTo(xs.px(v), ys.px(y));
      pen = true;
    });
    ctx.stroke();
    // A lone point above the axis (or with an infinite loss) is an open ring at the top.
    ctx.fillStyle = c.train;
    for (const [v, y] of data.dots) {
      const onScale = Number.isFinite(y) && y <= data.y.hi;
      ctx.beginPath();
      ctx.arc(xs.px(v), onScale ? ys.px(y) : m.t + 4, 2.5, 0, Math.PI * 2);
      if (onScale) ctx.fill();
      else ctx.stroke();
    }
    if (!stable && Number.isFinite(data.now)) {
      drawTangent(ctx, c, xs, ys, range, data, cur);
      drawCircle(ctx, c, xs.px(cur), ys.px(data.now), true);
    } else if (!stable && data.now === Infinity) {
      drawCircle(ctx, c, xs.px(cur), m.t + 6, false); // an infinite loss: an open ring at the top
    }
    ctx.restore();
    const marks = xAxis?.ticks(w - m.l - m.r);
    drawAxes(
      ctx,
      c,
      w,
      h,
      m,
      xs,
      ys,
      marks ? marks.map((k) => k.at) : niceTicks(range[0], range[1], 5),
      niceTicks(data.y.lo, data.y.hi, 4),
      marks && ((v) => marks.find((k) => k.at === v)?.text ?? ''),
    );
    drawLegend(
      ctx,
      c,
      m,
      [
        { label: plainMixed(lossName, macros), color: c.train, kind: 'line' },
        { label: 'now', color: c.val, kind: 'dot' },
        ...(data.slope !== null ? [{ label: 'slope', color: c.val, kind: 'line' as const }] : []),
      ],
      w - m.r,
    );
    // Outside the clip: a dot at an end of the axis is drawn whole, over the frame.
    if (stable) drawDot(ctx, c, xs, ys, range, data, cur, m.t);
  };

  const ref = usePlotCanvas(draw, [data, range, hostKey, lossName, macros, xAxis?.side]);
  // Kept (as a dash) while the slope is not finite, so a drag never changes the header's height.
  const slopeText = data && data.slope !== null ? `slope ${formatSlope(data.slope)}` : null;
  return (
    <div
      className={styles.panel}
      data-testid="loss-curve-1d"
      {...(stable && {
        'data-x': range?.join(' '),
        'data-y': data ? `${data.y.lo} ${data.y.hi}` : undefined,
        'data-painted': data?.pieces.map((q) => q.join(' ')).join(',') ?? '',
      })}
    >
      <div className={`${styles.head} ${styles.headWrap} ${own.head}`} data-panel-head="">
        <span className={styles.title}>{title}</span>
        {diverged ? <span data-testid="curve1d-diverged">Diverged</span> : null}
        {slopeText && (
          <span className={own.slope} data-testid="curve1d-slope">
            {slopeText}
          </span>
        )}
      </div>
      {controls}
      <div className={styles.plot}>
        <canvas ref={ref} aria-label="Loss against one parameter" />
        <AxisLabels x={xLabel} y={lossName} right={xAxis?.side} />
      </div>
    </div>
  );
}
