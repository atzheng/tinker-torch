import type { StateCreator } from 'zustand';
import {
  hasTable,
  isRealSet,
  loadRealSet,
  makeRng,
  registerCsv,
  numericColumns,
  sample,
  setColumns,
  type DataConfig,
  type CsvBuild,
  type DataInfo,
  type DatasetName,
  type Dataset,
  type Graph,
} from '@tinker/core';
import { parseRoute } from '../routes/lectureRoute.js';
import { initialGraph } from './graphSlice.js';
import type { Store } from './store.js';

/**
 * Data slice (tinker-27m.5). The dataset is always `sample(graph.data)`: it is recomputed whenever
 * `graph.data` changes identity (a data action, undo, redo, load), by the subscription in `store.ts`.
 * Consumers (fit plot, engine driver) only read `dataset`; no other slice stores sampled rows.
 *
 *   dataset  - xTrain / xVal are stored standardised when graph.data.standardize is on; `domain`
 *              stays in raw units; `dataset.info` is the DataInfo that `analyse()` needs.
 *   dataInfo - same object as `dataset.info`.
 */
export type DataSlice = {
  dataset: Dataset;
  dataInfo: DataInfo;
  /**
   * Patch `graph.data` (clamped to the schema ranges). One undo step per call (through
   * `graphSlice.apply`; no step when nothing changes), because history holds whole graphs
   * including `graph.data`. When the set changes to one with different columns, the Input pieces' columns
   * become all columns of the new set; otherwise they are kept.
   */
  setData: (patch: Partial<DataConfig>) => void;
  /**
   * Switch to a dataset by name. A bundled real set is loaded first (its rows are a bundled file,
   * fetched from the app's own origin on demand); a failure sets the toast `error`.
   */
  chooseSet: (name: DatasetName) => Promise<void>;
  /** File name or URL of the opened CSV (null before one is opened); the Data menu labels the csv set with it. */
  csvName: string | null;
  /** Makes a built CSV the `csv` dataset and switches to it (one undo step). */
  openCsv: (build: CsvBuild, name: string) => void;
  /** New seed derived from the current one through core/rng (no Math.random), then re-sample. */
  resample: () => void;
  /** Set which columns an Input piece uses (kept in dataset order, at least one). */
  setInputColumns: (id: string, columns: string[]) => void;
};

const inLesson = (): boolean => parseRoute(globalThis.location?.hash ?? '').kind === 'lesson';

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function sanitizeData(d: DataConfig): DataConfig {
  const seed = Number.isFinite(d.seed) ? Math.trunc(d.seed) : 0;
  return {
    ...d,
    n: Math.round(clamp(Number.isFinite(d.n) ? d.n : 40, 10, 500)),
    noise: clamp(Number.isFinite(d.noise) ? d.noise : 0, 0, 1),
    val: clamp(Number.isFinite(d.val) ? d.val : 0, 0, 0.5),
    seed: clamp(seed, -2147483648, 4294967295),
  };
}

export const createDataSlice: StateCreator<Store, [], [], DataSlice> = (set, get) => {
  // get() is not populated yet while slices are being created.
  const initial = sample(initialGraph().data);
  return {
    dataset: initial,
    dataInfo: initial.info,
    csvName: null,
    chooseSet: async (name) => {
      // No await for a generator or a loaded set, so the change is applied synchronously.
      if (isRealSet(name) && !hasTable(name)) {
        try {
          await loadRealSet(name);
        } catch {
          set({ error: 'The dataset could not be loaded. Reload the page and try again.' });
          return;
        }
        // A lesson opened while the rows loaded: the choice was the app's, not the lesson's.
        if (inLesson()) return;
      }
      // A real dataset has raw columns on very different scales: start with Standardise on.
      get().setData({ set: name, ...(isRealSet(name) ? { standardize: true } : {}) });
    },
    openCsv: (build, name) => {
      if (inLesson()) return; // a CSV still being fetched when the lesson opened
      const { graph } = get();
      registerCsv(build);
      set({ csvName: name });
      // Already on csv: a new file must re-sample even though the settings are the same, so the
      // seed (which drives the split) changes too.
      get().setData({
        set: 'csv',
        standardize: true,
        ...(graph.data.set === 'csv'
          ? {
              seed: makeRng(graph.data.seed)
                .fork('csv')
                .int(2 ** 31),
            }
          : {}),
      });
    },
    setData: (patch) => {
      if (patch.set !== undefined && isRealSet(patch.set) && !hasTable(patch.set)) return;
      const { graph, dataInfo } = get();
      const data = sanitizeData({ ...graph.data, ...patch });
      let next: Graph = { ...graph, data };
      if (data.set !== graph.data.set) {
        const info = sample({ ...data, n: 10 }).info;
        if (info.columns.join() !== dataInfo.columns.join()) {
          // Sequential core edits, applied once below, so the data change and the resets are one undo step.
          const locked = get().preset?.locked ?? [];
          for (const n of graph.nodes) {
            if (n.type !== 'input') continue;
            const r = setColumns(next, n.id, numericColumns(info), { locked });
            if (!r.ok) {
              get().apply(
                locked.includes(n.id)
                  ? {
                      ok: false,
                      error:
                        'This dataset needs different input columns, but the Input piece is locked.',
                    }
                  : r,
              );
              return;
            }
            next = r.graph;
          }
        }
      }
      if (JSON.stringify(next) === JSON.stringify(graph)) return;
      get().apply({ ok: true, graph: next });
    },
    resample: () => {
      const { graph, setData } = get();
      setData({
        seed: makeRng(graph.data.seed)
          .fork('resample')
          .int(2 ** 31),
      });
    },
    setInputColumns: (id, columns) => {
      const { graph, dataInfo } = get();
      const keep = dataInfo.columns.filter((c) => columns.includes(c));
      if (keep.length === 0) return;
      const locked = get().preset?.locked ?? [];
      get().apply(setColumns(graph, id, keep, { locked }));
    },
  };
};
