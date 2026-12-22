import { useMemo } from 'react';
import { nameOfNode, parsePort } from '@tinker/core';
import { useLossName } from '../state/nodeNames.js';
import { Tex, TexText } from '../tex/Tex.js';
import { listParams } from '../plot/lossCurve1d.js';
import { STEP_LOG_MAX_PARAMS } from '../state/trainSlice.js';
import { useUiLabel } from '../state/disclosure.js';
import { useStore } from '../state/store.js';
import styles from './Results.module.css';
import own from './StepLog.module.css';

const num = (v: number | null): string => (v === null || !Number.isFinite(v) ? '' : v.toFixed(4));

/**
 * Step log (tinker-6t7.10): one row per press of Step. Columns: step, each parameter AFTER the
 * step, the prediction (first prediction pin at those parameters; first training example when the
 * model has inputs), the slope of the loss per parameter at the parameters BEFORE the step (the
 * gradient the update used; left out unless plain SGD, full batch, no dropout, where the full-batch slope is
 * not what the step applied) and the loss the step measured BEFORE the update. Opt-in
 * (`panel-step-log`); small models only.
 */
export function StepLog() {
  const host = useStore((s) => s.host);
  const order = useStore((s) => s.analysis.order);
  const rows = useStore((s) => s.stepLog);
  const lesson = useStore((s) => s.preset?.names);
  const params = useMemo(
    () => (host ? listParams(host, order, lesson) : []),
    [host, order, lesson],
  );
  const lossName = useLossName();
  const freeBias = useStore((s) => {
    const ref = s.graph.predictions[0];
    const id = ref === undefined ? undefined : parsePort(ref).node;
    return (
      s.graph.nodes.some((n) => n.id === id && n.type === 'bias') &&
      !s.graph.edges.some((e) => parsePort(e[1]).node === id)
    );
  });
  const predRef = useStore((s) => s.graph.predictions[0]);
  if (!host || params.length === 0) return null;
  const small = params.length <= STEP_LOG_MAX_PARAMS;
  const full = params.map((p) =>
    p.named ? p.label : p.label.replace(/\$/g, '').replace(/[{}]/g, ''),
  );
  const sym = full.map((n) => n.split(' ').slice(-1)[0] ?? n);
  // the bare symbol (b, W1) when it is unique, else the piece name too
  const names = full.map((n, i) =>
    !params[i]?.named && sym.filter((x) => x === sym[i]).length === 1 ? (sym[i] ?? n) : n,
  );
  // A named free Bias that is the prediction already has its column: a second one would repeat it.
  // Any other prediction keeps a column, headed by the pinned value's own symbol when it has one.
  const pred = predRef === undefined ? undefined : parsePort(predRef).node;
  const isParam = pred !== undefined && params.some((p) => p.axis.node === pred);
  const hidePred = isParam && nameOfNode(lesson, pred) !== undefined && freeBias;
  const predSymbol = pred === undefined || isParam ? undefined : nameOfNode(lesson, pred)?.symbol;
  const hasSlope = rows.some((r) => r.slopes !== null);
  const panelTitle = useUiLabel('panel-step-log', 'Steps');
  return (
    <div className={styles.panel} data-testid="step-log">
      <div className={styles.head} data-panel-head="">
        <span className={styles.title}>{panelTitle}</span>
      </div>
      {!small ? (
        <p className={own.note} data-testid="step-log-large">
          The step log is for models with at most {STEP_LOG_MAX_PARAMS} parameters.
        </p>
      ) : rows.length === 0 ? (
        <p className={own.note} data-testid="step-log-empty">
          Press Step to add a row.
        </p>
      ) : (
        <div className={own.wrap}>
          <p className={own.caption}>
            {hidePred ? 'Parameters are' : 'Parameters and ŷ are'} after the step; slope and loss
            are before it.
            {hasSlope ? ' New value = old value - learning rate x slope.' : ''}
          </p>
          <table className={own.table}>
            <thead>
              <tr>
                <th scope="col">step</th>
                {names.map((n, i) => (
                  <th key={params[i]?.key} scope="col">
                    <TexText>{n}</TexText>
                  </th>
                ))}
                {!hidePred && (
                  <th scope="col">{predSymbol === undefined ? 'ŷ' : <Tex src={predSymbol} />}</th>
                )}
                {hasSlope &&
                  names.map((n, i) => (
                    <th key={`s${params[i]?.key}`} scope="col">
                      slope <TexText>{n}</TexText>
                    </th>
                  ))}
                <th scope="col">{lossName ? <TexText>{lossName}</TexText> : 'loss'}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.step} data-testid="step-log-row">
                  <td>{r.step}</td>
                  {r.values.map((v, i) => (
                    <td key={i}>{num(v)}</td>
                  ))}
                  {!hidePred && <td>{num(r.prediction)}</td>}
                  {hasSlope && r.slopes?.map((v, i) => <td key={`s${i}`}>{num(v)}</td>)}
                  <td>{num(r.loss)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
