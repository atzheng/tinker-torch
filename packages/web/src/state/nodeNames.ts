/**
 * Lesson names in the web app (CONTRACTS.md section 12, "Node names"). Every view that names a
 * node reads it through here; the choice of symbol or title is `core/names.ts`.
 */
import {
  nameOfNode,
  parsePort,
  plainLabel,
  symbolLabel,
  texToPlain,
  type Macros,
  type NodeId,
  type NodeName,
} from '@tinker/core';
import { useStore } from './store.js';

/** A node's name as set by the lesson, with the macros its TeX needs; `text` is safe to show raw. */
export type UsedName = NodeName & { macros: Macros | undefined; text: string };

/** The lesson's name for node `id`, or undefined when it has none. */
export function useNodeName(id: NodeId | undefined): UsedName | undefined {
  const name = useStore((s) => (id === undefined ? undefined : nameOfNode(s.preset?.names, id)));
  const macros = useStore((s) => s.preset?.macros);
  return name && { ...name, macros, text: plainLabel(name, macros) as string };
}

/** `aria-label` form of a node: the type and the lesson's plain name, or the id as before. */
export function useNodeAria(): (id: NodeId, type: string) => string {
  const names = useStore((s) => s.preset?.names);
  const macros = useStore((s) => s.preset?.macros);
  return (id, type) => `${type} ${plainLabel(nameOfNode(names, id), macros) ?? id}`;
}

/** The loss node's symbol or title (mixed `$...$` text), or undefined: axis and column headings. */
export function useLossName(): string | undefined {
  return useStore((s) =>
    s.graph.loss === null
      ? undefined
      : symbolLabel(nameOfNode(s.preset?.names, parsePort(s.graph.loss).node)),
  );
}

/** TeX (no dollars) of the symbol the lesson gives the Target, or undefined (then it is `y`). */
export function useTargetSymbol(): string | undefined {
  return useStore((s) => {
    const target = s.graph.nodes.find((n) => n.type === 'target');
    return target && nameOfNode(s.preset?.names, target.id)?.symbol;
  });
}

/** Mixed `$...$` text as plain text, for `<option>`, `title` and canvas text. */
export function plainMixed(s: string, macros: Macros | undefined): string {
  return s.replace(/\$([^$]*)\$/g, (_, tex: string) => texToPlain(tex, macros));
}
