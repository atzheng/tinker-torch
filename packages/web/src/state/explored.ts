/**
 * What each parameter of the current run has visited, for the app's 1-D loss curve (tinker-oo0).
 * The panel is unmounted on the other tab, so this follows the published parameters from a store
 * subscription instead. Only while the preset lists the panel; at most `MAX_PARAMS` small entries,
 * whatever the model size or the length of the run.
 */
import type { StoreApi } from 'zustand';
import { MAX_PARAMS, nextAxisRange, visit, type Visited } from '../plot/lossCurve1d.js';
import type { Store } from './store.js';

export type Explored = { visited: Visited | null; range: [number, number] | null };

/** In the order of `listParams`. */
let entries: Explored[] = [];
/** The last state looked at; null while not tracking. */
let seen: Pick<Store, 'host' | 'graph' | 'runId' | 'step'> & { content: string } = blank();
let tracking = false;

function blank(): typeof seen {
  return { host: null, graph: null as never, runId: -1, step: 0, content: '' };
}

function add(e: Explored, value: number): void {
  e.visited = visit(e.visited, value);
  if (e.visited) e.range = nextAxisRange(e.range, e.visited, value);
}

function update(s: Store): void {
  if (!s.show?.ui?.includes('panel-loss-1d')) {
    if (tracking) [entries, seen, tracking] = [[], blank(), false];
    return;
  }
  const { host, graph, runId, step } = s;
  if (tracking && host === seen.host && graph === seen.graph && runId === seen.runId) return;
  // By content: a hand edit and moving a piece copy the graph.
  let content = seen.content;
  if (graph !== seen.graph) {
    const { nodes, edges, predictions, loss, data } = graph;
    content = JSON.stringify([nodes, edges, predictions, loss, data]);
  }
  // A new run, another graph, or a step counter that went back.
  if (runId !== seen.runId || content !== seen.content || step < seen.step) entries = [];
  seen = { host, graph, runId, step, content };
  tracking = true;
  if (!host) return;
  let n = 0;
  for (const node of s.analysis.order) {
    const p = Object.hasOwn(host, node) ? host[node] : undefined;
    for (const arr of [p?.W, p?.b]) {
      for (let i = 0; arr && i < arr.length && n < MAX_PARAMS; i++, n++) {
        add((entries[n] ??= { visited: null, range: null }), arr[i] as number);
      }
    }
  }
}

/** Parameter `index` of `listParams`; undefined while not tracking. */
export function exploredOf(index: number): Explored | undefined {
  return entries[index];
}

/** The picker put parameter `index` on the axis: it starts afresh from its current value. */
export function restartExplored(index: number, value: number): void {
  if (!entries[index]) return;
  const e: Explored = { visited: null, range: null };
  add(e, value);
  entries[index] = e;
}

/** Subscribe once (store.ts), before any component does, so a render sees the current values. */
export function attachExplored(store: StoreApi<Store>): void {
  store.subscribe(() => update(store.getState())); // the listener argument can be stale
}
