import { useCallback, useMemo } from 'react';
import { exampleSource, exampleStats, parsePort, resolveEdge, type LossMode } from '@tinker/core';
import { beginWeightEdit } from '../../canvas/weightEdit.js';
import { useStore } from '../../state/store.js';
import { endOpenEdit } from './openEdit.js';
import { cleanFloat, meanLoss, zeroWhereRight } from './values.js';

/** What a parameter id names in the lesson's model. */
export type ParamInfo = {
  /** One sentence for the lesson author when `id` cannot be set; else null. */
  problem: string | null;
  kind: 'bias' | 'scalew';
  /** The stored number; undefined until the training engine has built the model. */
  value: number | undefined;
};

export function useParamInfo(id: string): ParamInfo {
  const type = useStore((s) => s.graph.nodes.find((n) => n.id === id)?.type);
  const kind = type === 'scalew' ? 'scalew' : 'bias';
  const raw = useStore((s) => {
    const layer = s.host && Object.hasOwn(s.host, id) ? s.host[id] : undefined;
    return (kind === 'bias' ? layer?.b : layer?.W)?.[0];
  });
  const problem =
    type === undefined
      ? `There is no piece "${id}" in this lesson's model.`
      : type !== 'bias' && type !== 'scalew'
        ? `The piece "${id}" is not a parameter: give the id of a Weight or Bias piece.`
        : null;
  return { problem, kind, value: problem ? undefined : raw };
}

/**
 * One parameter of the model, by the id of its Weight or Bias piece. `set` writes it as one undo
 * step (nothing happens for an unknown id, or before the model is built); values are kept within
 * -100 to 100. `problem` is a sentence when the id is wrong.
 *
 * @example const { value, set } = useParam('bias'); // <button onClick={() => set(0.3)}>
 */
export function useParam(id: string): {
  value: number | undefined;
  set: (value: number) => void;
  problem: string | null;
} {
  const { problem, kind, value } = useParamInfo(id);
  const set = useCallback(
    (v: number) => {
      if (problem) return;
      endOpenEdit();
      const edit = beginWeightEdit({ kind, node: id });
      edit?.set(v);
      edit?.commit();
    },
    [id, kind, problem],
  );
  return { value: value === undefined ? undefined : cleanFloat(value), set, problem };
}

/**
 * Repairs per-example losses at a predicted probability of exactly 0 or 1 (see `zeroWhereRight`).
 * The returned function keeps its identity.
 */
export function useBoundaryFix(): (losses: Float32Array) => Float32Array {
  return useCallback((losses: Float32Array) => {
    if (!losses.some(Number.isNaN)) return losses;
    const s = useStore.getState();
    const src = exampleSource(s.graph, s.analysis);
    if (src?.type !== 'log_loss') return losses;
    let from: string | undefined;
    for (const e of s.graph.edges) {
      const r = resolveEdge(s.graph.nodes, e);
      if (r.ok && r.to.node === src.id && r.to.port === 'pred') from = r.from.node;
    }
    const pin = s.graph.predictions.findIndex((p) => parsePort(p).node === from);
    const n = s.dataset.info.columns.length === 0 ? 1 : s.dataset.nTrain;
    const preds =
      pin < 0
        ? null
        : s.predictPins(s.dataset.xTrain.slice(0, n * s.dataset.info.columns.length), n);
    const out = preds?.[pin];
    return out ? zeroWhereRight(losses, s.dataset.yTrain, out) : losses;
  }, []);
}

/** The training score now: a number (Infinity when some example has probability 0), or why not. */
export type LossValue = { value: number | null; problem: string | null; diverged: boolean };

export function useLossValue(mode: LossMode): LossValue {
  const live = useStore((s) => s.liveLoss?.train ?? null);
  const host = useStore((s) => s.host);
  const graph = useStore((s) => s.graph);
  const analysis = useStore((s) => s.analysis);
  const dataset = useStore((s) => s.dataset);
  const diverged = useStore((s) => s.diverged);
  const probIssue = useStore((s) => s.probIssue);
  const canTrain = useStore((s) => s.canTrain);
  const exampleLosses = useStore((s) => s.exampleLosses);
  const fix = useBoundaryFix();
  return useMemo(() => {
    const out = (value: number | null, problem: string | null = null) => ({
      value,
      problem,
      diverged,
    });
    if (!canTrain) return out(null);
    if (mode !== 'likelihood' && live !== null) {
      return out(mode === 'total' ? live * dataset.nTrain : live);
    }
    // Likelihood, or a loss that is not finite: read the examples.
    const raw = exampleLosses('train');
    if (!raw) {
      return out(
        null,
        mode === 'likelihood' ? 'This model has no likelihood: use mode "mean".' : probIssue,
      );
    }
    const losses = fix(raw);
    if (mode === 'likelihood') {
      const lik = exampleStats(losses).likelihood;
      return Number.isNaN(lik) ? out(null, probIssue) : out(lik);
    }
    const mean = meanLoss(losses);
    if (Number.isNaN(mean)) return out(null, probIssue);
    return out(mode === 'total' ? mean * dataset.nTrain : mean);
    // `host` stands for every change of the parameters
  }, [mode, live, host, graph, analysis, dataset, diverged, probIssue, canTrain, exampleLosses]);
}

/**
 * The training loss of the current parameters (mean over the examples): a number, `Infinity` when
 * an example has probability 0, or undefined while there is none (never NaN).
 *
 * @example const loss = useLoss(); // {loss !== undefined && loss < 0.62 && <p>Found it</p>}
 */
export function useLoss(): number | undefined {
  return useLossValue('mean').value ?? undefined;
}
