import { useId, useMemo } from 'react';
import {
  analyse,
  connect,
  isVariadicPort,
  resolveEdge,
  type Graph,
  type PortRef,
} from '@tinker/core';
import { commitWeightEdits } from '../../canvas/weightEdit.js';
import { useStore } from '../../state/store.js';
import { TexText } from '../../tex/Tex.js';
import { endOpenEdit } from './openEdit.js';
import { Problem } from './Problem.js';
import styles from './kit.module.css';

/** One choice of a `Swap`: the id of a piece of the model, and its label (`$...$` for maths). */
export type SwapOption = { from: string; label: string };

/**
 * Props of `Swap`.
 *
 * @example { into: 'loss', options: [{ from: 'err', label: 'Squared' }, { from: 'abs', label: 'Absolute' }] }
 */
export type SwapProps = {
  /** The input to rewire: a piece id (`loss`), or `id.port` where a piece has several (`err.pred`). */
  into: string;
  /** Two or more pieces already in the model that can feed `into`. */
  options: SwapOption[];
  /** The legend, with `$...$` for maths. Default "Choose one". */
  title?: string;
};

/** The id of the piece that feeds `into`, if any. */
function feeder(graph: Graph, into: PortRef): string | undefined {
  for (const edge of graph.edges) {
    const r = resolveEdge(graph.nodes, edge);
    const at = r.ok ? resolveEdge(graph.nodes, [edge[0], into]) : null;
    if (r.ok && at?.ok && at.to.node === r.to.node && at.to.port === r.to.port) return r.from.node;
  }
  return undefined;
}

/** Why the control cannot work, as one sentence for the lesson author; null when it can. */
function problemOf(
  graph: Graph,
  into: string,
  options: SwapOption[],
  trainable: boolean,
  dataInfo: Parameters<typeof analyse>[1],
): string | null {
  if (options.length < 2) return 'A Swap needs at least two options.';
  const ids = new Set(graph.nodes.map((n) => n.id));
  const wanted = [into.split('.')[0] as string, ...options.map((o) => o.from)];
  const missing = wanted.find((id) => !ids.has(id));
  if (missing !== undefined) return `There is no piece "${missing}" in this lesson's model.`;
  if (new Set(options.map((o) => o.from)).size < options.length) {
    return 'Each option of a Swap needs its own piece.';
  }
  const now = feeder(graph, into);
  for (const { from } of options) {
    if (from === now) continue;
    const r = connect(graph, from, into);
    const cannot = (why: string) => `A Swap cannot wire "${from}" into "${into}": ${why}`;
    if (!r.ok) return cannot(r.error);
    // A port that takes many wires would keep the old one: that is adding, not swapping.
    const at = resolveEdge(graph.nodes, [from, into]);
    const type = at.ok ? graph.nodes.find((n) => n.id === at.to.node)?.type : undefined;
    if (at.ok && type !== undefined && isVariadicPort(type, at.to.port)) {
      return cannot('that input takes many wires.');
    }
    // While the student has the model broken, any choice may be part of the repair.
    if (trainable) {
      const issue = analyse(r.graph, dataInfo).issues[0];
      if (issue) return cannot(issue.message);
    }
  }
  return null;
}

/**
 * Radio buttons that choose which piece feeds an input, such as the loss that is averaged. Choosing
 * one rewires the model, also where the model file locks the piece (a lock holds against the
 * student's canvas gestures, not against the lesson's own control). It is one undo step; an edit in
 * progress (a dial drag) is kept first, as its own step. Parameters keep their values, and a
 * `LossCurve` starts afresh. The choice shown is read from the model, so undo and the canvas move
 * it too; when no option is wired, none is selected.
 *
 * @example <Swap title="Loss" into="loss" options={[{ from: 'err', label: 'Squared' }, { from: 'abs', label: 'Absolute' }]} />
 */
export function Swap({ into, options, title = 'Choose one' }: SwapProps) {
  const name = useId();
  const graph = useStore((s) => s.graph);
  const dataInfo = useStore((s) => s.dataInfo);
  const trainable = useStore((s) => s.analysis.trainable);
  const problem = useMemo(
    () => problemOf(graph, into, options, trainable, dataInfo),
    [graph, into, options, trainable, dataInfo],
  );
  if (problem) return <Problem text={problem} />;
  const now = feeder(graph, into);

  const choose = (from: string) => {
    endOpenEdit(); // a dial's drag or keys: its own undo step, before this one
    commitWeightEdits(); // and a drag on the model canvas
    const s = useStore.getState();
    s.apply(connect(s.graph, from, into)); // no `locked`: this is the lesson author's control
  };

  return (
    <fieldset className={styles.swap} data-testid="swap">
      <legend>
        <TexText>{title}</TexText>
      </legend>
      <div className={styles.swapOptions}>
        {options.map((o) => (
          <label key={o.from} className={styles.swapOption}>
            <input
              type="radio"
              name={name}
              value={o.from}
              checked={now === o.from}
              onChange={() => choose(o.from)}
            />
            <span>
              <TexText>{o.label}</TexText>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
