import { useMemo, useState } from 'react';
import { listParams, type CurveParam } from '../plot/lossCurve1d.js';
import { exploredOf, restartExplored } from '../state/explored.js';
import { useUiLabel, useUiOption, useUiShown } from '../state/disclosure.js';
import { useStore } from '../state/store.js';
import { plainMixed, useLossName } from '../state/nodeNames.js';
import { LossCurveView } from './LossCurveView.js';
import styles from './Results.module.css';
import own from './LossCurve1D.module.css';

/**
 * 1-D loss curve (tinker-6t7.2): the training loss against one parameter while every other
 * parameter stays at its current value. The dot is the current value; it moves live while the
 * weight is dragged or the model trains. Options: which parameter is the axis, paint only the
 * values visited so far ("explored only"), and the tangent line with its slope. Shown whenever
 * the model has a parameter.
 */
export function LossCurve1D() {
  const host = useStore((s) => s.host);
  const order = useStore((s) => s.analysis.order);
  const names = useStore((s) => s.preset?.names);
  const params = useMemo(() => (host ? listParams(host, order, names) : []), [host, order, names]);
  if (!host || params.length === 0) return null;
  return <Panel params={params} hostKey={host} />;
}

function Panel({ params, hostKey }: { params: ReturnType<typeof listParams>; hostKey: object }) {
  const graph = useStore((s) => s.graph);
  const runId = useStore((s) => s.runId);
  // What the explored values belong to. By content: a hand edit and moving a piece copy the graph.
  const runKey = useMemo(() => {
    const { nodes, edges, predictions, loss, data } = graph;
    return JSON.stringify([runId, nodes, edges, predictions, loss, data]);
  }, [runId, graph]);
  const showAxis = useUiShown('loss-1d-axis');
  const showExplored = useUiShown('loss-1d-explored');
  const showTangent = useUiShown('loss-1d-tangent');
  const panelTitle = useUiLabel('panel-loss-1d', 'Loss vs parameter');

  const [pick, setPick] = useState('');
  const macros = useStore((s) => s.preset?.macros);
  const lossName = useLossName() ?? 'loss';
  const [explored, setExplored] = useUiOption('loss-1d-explored');
  const [tan, setTan] = useUiOption('loss-1d-tangent');
  const param = (params.find((p) => p.key === pick) ?? params[0]) as CurveParam; // params is not empty
  const controls = (showAxis || showExplored || showTangent) && (
    <div className={own.opts}>
      {showAxis && params.length > 1 && (
        <select
          className={styles.picker}
          value={param.key}
          onChange={(e) => {
            const i = params.findIndex((p) => p.key === e.target.value);
            restartExplored(i, params[i]?.value ?? Number.NaN);
            setPick(e.target.value);
          }}
          data-testid="loss-1d-axis"
          aria-label="Parameter on the axis"
        >
          {params.map((p) => (
            <option key={p.key} value={p.key}>
              {p.named
                ? plainMixed(p.label, macros)
                : p.label.replace(/\$/g, '').replace(/[{}]/g, '')}
            </option>
          ))}
        </select>
      )}
      {showExplored && (
        <label className={styles.toggle}>
          <input
            type="checkbox"
            checked={explored}
            onChange={(e) => setExplored(e.target.checked)}
            data-testid="loss-1d-explored"
          />
          Explored only
        </label>
      )}
      {showTangent && (
        <label className={styles.toggle}>
          <input
            type="checkbox"
            checked={tan}
            onChange={(e) => setTan(e.target.checked)}
            data-testid="loss-1d-tangent"
          />
          Tangent
        </label>
      )}
    </div>
  );
  return (
    <LossCurveView
      param={param}
      hostKey={hostKey}
      runKey={runKey}
      kept={() => exploredOf(params.indexOf(param))}
      title={panelTitle}
      lossName={lossName}
      xLabel={param.label}
      explored={explored}
      tangent={tan}
      controls={controls}
    />
  );
}
