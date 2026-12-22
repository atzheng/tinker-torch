import type { StateCreator } from 'zustand';
import type { Check, Graph, HostParams, Macros, Names, NodeId, Show } from '@tinker/core';

/** What a loaded preset leaves in the store (CONTRACTS.md section 12). */
export type ActivePreset = {
  title: string;
  prompt?: string;
  instructions?: string[];
  /** Label overrides by UI id; read with `useUiLabel`. */
  labels?: Record<string, string>;
  /** Lesson names of nodes and the KaTeX macros they use; read through `state/nodeNames.ts`. */
  names?: Names;
  macros?: Macros;
  /** Set on the copy an edit makes to drop a removed node's name: the preset it is a copy of. */
  origin?: ActivePreset;
  checks?: Check[];
  /** Initial panel toggle states (`Preset.options`); read with `useUiOption`. */
  options?: Record<string, boolean | string>;
  /** Locked piece ids that exist in the loaded graph (unknown ids in the file are ignored). */
  locked: NodeId[];
};

/** The identity of a preset across the copies edits make of it (prompt and toggle state follow it). */
export const presetKey = (p: ActivePreset | null): ActivePreset | null => p?.origin ?? p;

/**
 * `preset` after an edit from `before` to `after`: a node that was removed, or replaced by another
 * type of piece under its id, loses its name, so a later piece that reuses the id does not get it.
 */
export function pruneNames(
  preset: ActivePreset | null,
  before: Graph,
  after: Graph,
): ActivePreset | null {
  if (!preset?.names) return preset;
  const type = new Map(after.nodes.map((n) => [n.id, n.type]));
  const gone = new Set(before.nodes.filter((n) => type.get(n.id) !== n.type).map((n) => n.id));
  const all = Object.entries(preset.names);
  const kept = all.filter(([id]) => !gone.has(id));
  if (kept.length === all.length) return preset;
  const { names: _, ...rest } = preset;
  return {
    ...rest,
    ...(kept.length > 0 ? { names: Object.fromEntries(kept) } : {}),
    origin: preset.origin ?? preset,
  };
}

export type PresetSlice = {
  /**
   * The preset of the current graph, or null. Its `locked` list is what every edit refuses to
   * change. It travels with the graph in the undo history (`graphSlice`): a file load sets it
   * together with the graph (`apply(edit, preset)`), undo and redo restore it, a plain file or
   * `loadGraph` (new graph) clears it.
   */
  preset: ActivePreset | null;
  /**
   * What the loaded preset shows (CONTRACTS.md section 12), or null: everything. Preset-level
   * state, not part of the undo history: only a file load (`apply(edit, preset, show)`) or a new
   * graph (`loadGraph`) changes it.
   */
  show: Show | null;
  /**
   * The parameter values a loaded file or preset carried (possibly for some nodes only), or null.
   * Reset returns to them (nodes without an entry are drawn from the seed). Travels with the
   * graph in the undo history (`pastStarts`); cleared by a new graph (`loadGraph`) and by loading
   * a file without params. Set by the file loader after `apply`.
   */
  startParams: HostParams | null;
  /** True once the person dismissed the prompt line of the current preset. */
  promptDismissed: boolean;
  /**
   * The student's own changes to panel toggles, valid only for the preset object and load epoch
   * they were made under (a different preset, or a new load, ignores them): the toggles start from
   * the preset's `options` again. Lives here, not in the panels, so a remount keeps the value.
   */
  optionEdits: {
    preset: ActivePreset | null;
    epoch: number;
    values: Record<string, boolean>;
  } | null;
  setOptionEdit: (id: string, value: boolean, epoch: number) => void;
  setPreset: (preset: ActivePreset | null) => void;
  setStartParams: (start: HostParams | null) => void;
  dismissPrompt: () => void;
};

export const createPresetSlice: StateCreator<PresetSlice, [], [], PresetSlice> = (set) => ({
  optionEdits: null,
  setOptionEdit: (id, value, epoch) =>
    set((s) => {
      const cur = s.optionEdits;
      const same = cur !== null && cur.preset === presetKey(s.preset) && cur.epoch === epoch;
      return {
        optionEdits: {
          preset: presetKey(s.preset),
          epoch,
          values: { ...(same ? cur.values : {}), [id]: value },
        },
      };
    }),
  preset: null,
  show: null,
  startParams: null,
  promptDismissed: false,
  setStartParams: (startParams) => set({ startParams }),
  setPreset: (preset) => set({ preset, promptDismissed: false }),
  dismissPrompt: () => set({ promptDismissed: true }),
});
