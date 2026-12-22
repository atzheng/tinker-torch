import { useMemo } from 'react';
import type { CurveParam } from '../../plot/lossCurve1d.js';
import { LossCurveView } from '../../results/LossCurveView.js';
import { useLossName, useNodeName } from '../../state/nodeNames.js';
import { useStore } from '../../state/store.js';
import { TexText } from '../../tex/Tex.js';
import { canonicalEdges } from '../session.js';
import { useParamInfo } from './hooks.js';
import { axisSide, axisTicks } from './numberLineLayout.js';
import { Problem } from './Problem.js';
import styles from './kit.module.css';

/**
 * Props of `LossCurve`.
 *
 * @example { param: 'bias', range: [0, 1], exploredOnly: true }
 */
export type LossCurveProps = {
  /** The node id of a Weight or Bias piece: the x axis. */
  param: string;
  /** A fixed x axis `[low, high]`. Without it the axis follows the values visited, at least 3 either side. */
  range?: [number, number];
  /**
   * Draw only what the student has passed through in this visit: what a drag or an arrow step
   * went over. A tap, Home, End, Page keys, undo or `useParam` jumps, painting a lone point.
   */
  exploredOnly?: boolean;
  /** Draw the tangent line and its slope. */
  tangent?: boolean;
  /** Heading, with `$...$` for maths. Default "Loss vs parameter". */
  title?: string;
  /**
   * Share the x axis of a `NumberLine` above: the same side margins and ticks, so a value is at the
   * same place in both. Give `range` the `NumberLine`'s `min` and `max`, and both the same width
   * (one `Stack`).
   */
  underNumberLine?: boolean;
};

/**
 * The training loss against one parameter, with a dot at its value. The y axis starts at 0 and
 * ends at a round number above most of the curve: it stays still while the dial moves and does not
 * show where the minimum is. A loss above it (or infinite) is an open circle at the top. Fills its
 * cell.
 *
 * @example <LossCurve param="bias" range={[0, 1]} exploredOnly />
 */
export function LossCurve({
  param,
  range,
  exploredOnly = false,
  tangent = false,
  title = 'Loss vs parameter',
  underNumberLine = false,
}: LossCurveProps) {
  const info = useParamInfo(param);
  const host = useStore((s) => s.host);
  const graph = useStore((s) => s.graph);
  const name = useNodeName(param);
  const lossName = useLossName() ?? 'loss';
  const targets = useStore((s) => s.dataset.yTrain);
  // Moving a parameter by hand copies the graph: only a change of the model starts over.
  const runKey = useMemo(
    () =>
      JSON.stringify([
        graph.nodes,
        canonicalEdges(graph),
        graph.data,
        graph.loss?.replace(/\.out$/, ''),
      ]),
    [graph],
  );
  if (info.problem) return <Problem text={info.problem} />;
  if (range && !(range[1] > range[0])) {
    return <Problem text="A LossCurve range needs its first number below its second." />;
  }
  if (underNumberLine && !range) {
    return <Problem text="A LossCurve under a NumberLine needs its min and max as the range." />;
  }
  const xAxis =
    underNumberLine && range
      ? {
          side: axisSide(targets),
          ticks: (width: number) => axisTicks(range[0], range[1], width),
        }
      : undefined;
  const label = name?.symbol !== undefined ? `$${name.symbol}$` : name?.title;
  const curve: CurveParam = {
    axis: { node: param, tensor: info.kind === 'bias' ? 'b' : 'W', index: 0 },
    key: param,
    value: info.value ?? Number.NaN,
    label: label ?? (info.kind === 'bias' ? '$b$' : '$w$'),
  };
  return (
    <div className={styles.fill}>
      {host && (
        <LossCurveView
          param={curve}
          hostKey={host}
          runKey={runKey}
          title={<TexText>{title}</TexText>}
          lossName={lossName}
          xLabel={curve.label}
          explored={exploredOnly}
          tangent={tangent}
          range={range}
          xAxis={xAxis}
          stable
        />
      )}
    </div>
  );
}
