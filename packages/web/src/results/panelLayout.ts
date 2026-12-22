/** Pure helpers for the results panels (tinker-ong): order, drop position, resize. No DOM, no React. */
import type { Show, ViewTab } from '@tinker/core';

export const PANEL_IDS = [
  'fit',
  'loss',
  'surface',
  'histogram',
  'loss-1d',
  'step-log',
  'examples',
  'class-bars',
] as const;
export type PanelId = (typeof PANEL_IDS)[number];
/** One weight per panel, plus `score`: the Loss panel's weight while it shows no chart. */
export type PanelWeights = Record<PanelId | 'score', number>;

/** The tab each panel belongs to (CONTRACTS.md section 9, "Tabs"): the fit and the target histogram describe the model; the rest describe the loss. */
export const PANEL_TAB: Record<PanelId, 'model' | 'loss'> = {
  fit: 'model',
  histogram: 'model',
  loss: 'loss',
  surface: 'loss',
  'loss-1d': 'loss',
  examples: 'loss',
  'step-log': 'loss',
  'class-bars': 'model',
};

/** Whether a panel is on screen with `tab` showing; with one tab shown (`split` false), or on the full tab, every panel the preset lists is. */
export function panelOnTab(
  id: PanelId,
  tab: ViewTab,
  split: boolean,
  panelTabs?: Show['panelTabs'],
): boolean {
  if (tab === 'code') return false; // the Code tab has no results panels (tinker-img.2)
  if (!split || tab === 'full') return true;
  return (panelTabs?.[id] ?? [PANEL_TAB[id]]).includes(tab);
}

/**
 * Whether the preset's `ui` list (undefined: everything) puts panel `id` on screen. The Loss panel
 * is also on screen for `panel-score` alone: the score readout without the loss-over-steps chart
 * (tinker-bo1). Only `panel-loss` itself adds the chart; see `lossChartShown`.
 */
export function panelListed(ui: readonly string[] | undefined, id: PanelId): boolean {
  if (ui === undefined || ui.includes(`panel-${id}`)) return true;
  return id === 'loss' && ui.includes('panel-score');
}

/** Whether the Loss panel draws its chart (with its log toggle, Restore best and pins): `panel-loss` is listed or there is no list. */
export function lossChartShown(ui: readonly string[] | undefined): boolean {
  return ui === undefined || ui.includes('panel-loss');
}

export const DEFAULT_ORDER: readonly PanelId[] = PANEL_IDS;
/**
 * Default shares of the stacked column, by what a panel holds: a plot 1, rows or cells that scroll (step log, examples)
 * 2/3, a single number (the Loss panel without its chart) 1/2. They never depend on the content,
 * so nothing moves while training.
 */
export const DEFAULT_WEIGHTS: PanelWeights = {
  fit: 1,
  loss: 1,
  surface: 1,
  histogram: 1,
  'loss-1d': 1,
  examples: 2 / 3,
  'step-log': 2 / 3,
  'class-bars': 1,
  score: 0.5,
};

/**
 * Default shares of the portrait row: all equal. Side by side a panel's share is its width, which
 * the score and its buttons need as much as a plot does. The row keeps its own weights, so a resize
 * in the column never narrows a panel here.
 */
export const DEFAULT_ROW_WEIGHTS: PanelWeights = {
  fit: 1,
  loss: 1,
  surface: 1,
  histogram: 1,
  'loss-1d': 1,
  examples: 1,
  'step-log': 1,
  'class-bars': 1,
  score: 1,
};

/**
 * `weights` with every visible panel raised to at least `MIN_SHARE` of the visible total, so the
 * first resize does not jump. From seven panels on that cannot be met, and nothing is raised.
 */
export function floorShares(
  weights: Readonly<PanelWeights>,
  visible: readonly PanelId[],
): PanelWeights {
  const low = new Set<PanelId>();
  let min = 0;
  for (;;) {
    const rest = visible.filter((p) => !low.has(p));
    const left = 1 - MIN_SHARE * low.size;
    if (left <= 0 || rest.length === 0) return { ...weights };
    min = (MIN_SHARE * rest.reduce((s, p) => s + weights[p], 0)) / left;
    const under = rest.filter((p) => weights[p] < min - 1e-9);
    if (under.length === 0) break;
    for (const p of under) low.add(p);
  }
  const out = { ...weights };
  for (const p of low) out[p] = min;
  return out;
}

/**
 * The weights the column lays out and resizes: without a loss chart the `loss` slot reads `score`,
 * so a resize of the chart and of the bare score are kept apart.
 */
export function shownWeights(stored: Readonly<PanelWeights>, chart: boolean): PanelWeights {
  return chart ? { ...stored } : { ...stored, loss: stored.score };
}

/** The inverse of `shownWeights`: what to store after a resize of the shown weights. */
export function storedWeights(
  shown: Readonly<PanelWeights>,
  stored: Readonly<PanelWeights>,
  chart: boolean,
): PanelWeights {
  return chart ? { ...shown } : { ...shown, loss: stored.loss, score: shown.loss };
}

/** A panel never shrinks below this share of the visible panels' total weight. */
export const MIN_SHARE = 0.15;

/**
 * Moves panel `id` so it ends at index `to` of the visible panels (counted without `id`, so
 * `to` is the number of other visible panels that stay above it). Hidden panels keep their place
 * relative to their neighbours: `id` goes right before the visible panel it now precedes, or right
 * after the last visible one.
 */
export function movePanel(
  order: readonly PanelId[],
  visible: ReadonlySet<PanelId>,
  id: PanelId,
  to: number,
): PanelId[] {
  const rest = order.filter((p) => p !== id);
  const vis = rest.filter((p) => visible.has(p));
  const k = Math.max(0, Math.min(vis.length, to));
  const anchor = vis[k];
  let at: number;
  if (anchor !== undefined) at = rest.indexOf(anchor);
  else {
    const last = vis[vis.length - 1];
    at = last === undefined ? rest.length : rest.indexOf(last) + 1;
  }
  return [...rest.slice(0, at), id, ...rest.slice(at)];
}

/** Where a dragged panel would land: how many of the other panels' midpoints (px) lie above `y`. */
export function dropIndex(otherMids: readonly number[], y: number): number {
  return otherMids.filter((m) => m < y).length;
}

/**
 * Drag the splitter between neighbours `a` (above) and `b` (below) by `dy` px of a column that is
 * `height` px tall and holds `visible` panels. Weights are shares of the column, so the shift is
 * `dy / height * total`; the pair's sum is kept and neither falls below `MIN_SHARE` of the total.
 */
export function resizePair(
  start: Readonly<PanelWeights>,
  visible: readonly PanelId[],
  a: PanelId,
  b: PanelId,
  dy: number,
  height: number,
): PanelWeights {
  const total = visible.reduce((s, p) => s + start[p], 0);
  const min = MIN_SHARE * total;
  const pair = start[a] + start[b];
  const want = start[a] + (dy / Math.max(1, height)) * total;
  const na = Math.min(Math.max(want, min), pair - min);
  return { ...start, [a]: na, [b]: pair - na };
}

/**
 * The panels lie in a column (landscape: stacked, split bars horizontal) or in a row (portrait:
 * side by side, split bars vertical). The reorder and resize maths above is one-dimensional: these
 * pick the coordinate along the panels' axis, so the same code serves both.
 */
export type Orientation = 'column' | 'row';

/** A rectangle's midpoint along the axis (y for a column, x for a row). */
export function midAlong(
  o: Orientation,
  r: { left: number; right: number; top: number; bottom: number },
): number {
  return o === 'row' ? (r.left + r.right) / 2 : (r.top + r.bottom) / 2;
}

/** A pointer position along the axis. */
export function posAlong(o: Orientation, p: { x: number; y: number }): number {
  return o === 'row' ? p.x : p.y;
}

/** A pointer movement along the axis. */
export function deltaAlong(o: Orientation, p: { dx: number; dy: number }): number {
  return o === 'row' ? p.dx : p.dy;
}

/** The container's extent along the axis (height for a column, width for a row). */
export function extentAlong(o: Orientation, r: { width: number; height: number }): number {
  return o === 'row' ? r.width : r.height;
}

/** Arrow key step between two panels, and the Shift+arrow step, as a share of the visible total. */
export const KEY_STEP_SHARE = 0.05;
export const KEY_STEP_SHARE_BIG = 0.15;

/**
 * One arrow key press on the separator between `a` and `b`: `dir` is the way the separator moves
 * (-1 up or left, +1 down or right). Same rules as a drag: the pair keeps its sum, neither goes
 * under `MIN_SHARE`.
 */
export function stepPair(
  start: Readonly<PanelWeights>,
  visible: readonly PanelId[],
  a: PanelId,
  b: PanelId,
  dir: -1 | 1,
  big: boolean,
): PanelWeights {
  return resizePair(start, visible, a, b, dir * (big ? KEY_STEP_SHARE_BIG : KEY_STEP_SHARE), 1);
}

/** The upper panel's share of the pair in percent, with the bounds `MIN_SHARE` allows (aria-value*). */
export function pairValues(
  weights: Readonly<PanelWeights>,
  visible: readonly PanelId[],
  a: PanelId,
  b: PanelId,
): { now: number; min: number; max: number } {
  const total = visible.reduce((s, p) => s + weights[p], 0);
  const pair = weights[a] + weights[b];
  const min = MIN_SHARE * total;
  return {
    now: Math.round((weights[a] / pair) * 100),
    min: Math.round((min / pair) * 100),
    max: Math.round(((pair - min) / pair) * 100),
  };
}
