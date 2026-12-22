import { resolveEdge, type Graph } from '@tinker/core';

/**
 * Whether the loss is exactly the mean, over the rows, of (prediction - target) squared, the
 * prediction being the piece `pred`. Anything else (another error, an added penalty, a broken wire)
 * is false.
 */
export function isSquaredError(graph: Graph, pred: string): boolean {
  const type = (id: string | undefined) => graph.nodes.find((n) => n.id === id)?.type;
  const into = (id: string | undefined) =>
    graph.edges.flatMap((e) => {
      const r = resolveEdge(graph.nodes, e);
      return r.ok && r.to.node === id ? [r.from.node] : [];
    });
  const only = (id: string | undefined, is: string) => {
    const [from, more] = into(id);
    return more === undefined && type(from) === is ? from : undefined;
  };
  const loss = graph.loss?.split('.')[0];
  if (type(loss) !== 'mean') return false;
  const diff = only(only(loss, 'square'), 'subtract');
  const args = into(diff);
  return args.length === 2 && args.includes(pred) && args.some((a) => type(a) === 'target');
}
