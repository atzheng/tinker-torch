import { useMemo } from 'react';
import type { CurveParam } from '../../plot/lossCurve1d.js';
import { LossCurveView } from '../../results/LossCurveView.js';
import { useLossName, useNodeName } from '../../state/nodeNames.js';
import { useStore } from '../../state/store.js';
import { useParamInfo } from './hooks.js';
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
  /** Draw only between the lowest and highest values the student has been to in this visit. */
  exploredOnly?: boolean;
  /** Draw the tangent line and its slope. */
  tangent?: boolean;
};

/**
 * The training loss against one parameter, with a dot at its value. The y axis fits the whole x
 * range, so it stays still while the dial moves; a loss above it (or infinite) is an open circle at
 * the top. Fills its cell.
 *
 * @example <LossCurve param="bias" range={[0, 1]} exploredOnly />
 */
export function LossCurve({ param, range, exploredOnly = false, tangent = false }: LossCurveProps) {
  const info = useParamInfo(param);
  const host = useStore((s) => s.host);
  const graph = useStore((s) => s.graph);
  const name = useNodeName(param);
  const lossName = useLossName() ?? 'loss';
  // Moving a parameter by hand copies the graph: only a change of the model starts over.
  const runKey = useMemo(() => JSON.stringify([graph.nodes, graph.edges, graph.data]), [graph]);
  if (info.problem) return <Problem text={info.problem} />;
  if (range && !(range[1] > range[0])) {
    return <Problem text="A LossCurve range needs its first number below its second." />;
  }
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
          title="Loss vs parameter"
          lossName={lossName}
          xLabel={curve.label}
          explored={exploredOnly}
          tangent={tangent}
          range={range}
          stable
        />
      )}
    </div>
  );
}
