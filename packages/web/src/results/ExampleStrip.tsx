import { useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { exampleSource } from '@tinker/core';
import { useStore } from '../state/store.js';
import { formatCell, maxFinite, NUMBERS_MAX, stripCells } from './exampleStripModel.js';
import styles from './Results.module.css';
import own from './ExampleStrip.module.css';

/**
 * Per-example strip (tinker-6t7.6): one cell per training example, in row order. For log loss and
 * cross-entropy a cell shows p of what happened (fill height; the number up to NUMBERS_MAX
 * examples) in the colour of the observed class; any other loss shows the per-example loss
 * (shade). Beyond NUMBERS_MAX the cells are small and wrap and the panel scrolls; the value of a
 * cell shows in the header on hover or tap. Recomputed once per published host.
 */
export function ExampleStrip() {
  return <ExampleStripView {...useExampleData()} title="Examples" format={formatCell} />;
}

/**
 * The data of the strip. `fix` may repair the per-example losses before they become cells (the
 * lesson kit does, at probabilities of exactly 0 and 1).
 */
export function useExampleData(fix?: (losses: Float32Array) => Float32Array) {
  const host = useStore((s) => s.host);
  const graph = useStore((s) => s.graph);
  const analysis = useStore((s) => s.analysis);
  const dataset = useStore((s) => s.dataset);
  const exampleLosses = useStore((s) => s.exampleLosses);
  const step = useStore((s) => s.step);
  // The loss that gets the darkest shade only grows, until the graph, the data or the run changes.
  const scale = useRef({ graph: graph as object, dataset: dataset as object, step, max: 0 });

  const data = useMemo(() => {
    const src = exampleSource(graph, analysis);
    const raw = src ? exampleLosses('train') : null;
    if (!src || !raw) return null;
    const losses = fix ? fix(raw) : raw;
    const mode = src.type === 'log_loss' || src.type === 'cross_entropy' ? 'prob' : 'loss';
    const sc = scale.current;
    if (sc.graph !== graph || sc.dataset !== dataset || step < sc.step) sc.max = 0;
    sc.graph = graph;
    sc.dataset = dataset;
    sc.step = step;
    sc.max = Math.max(sc.max, maxFinite(losses));
    const cells = stripCells(
      losses,
      dataset.yTrain,
      mode,
      dataset.info.kind !== 'regression',
      sc.max,
    );
    return { mode, cells };
    // `host` stands for every change of the parameters
  }, [host, graph, analysis, dataset, exampleLosses, step]);

  return { data, graph, dataset };
}

/** One shape per class (class c uses `c mod 6`), so a class is not told by colour alone. */
const MARKS = ['○', '●', '▲', '■', '◆', '✚'];
const colorOf = (cls: number): string => (cls >= 0 ? `var(--class-${cls % 6})` : 'var(--accent)');

/** The drawing of the strip from its props: the app's panel and the lesson kit's `Examples`. */
export function ExampleStripView({
  data,
  graph,
  dataset,
  title,
  format,
  classNames,
}: ReturnType<typeof useExampleData> & {
  title: ReactNode;
  format: (v: number) => string;
  /** Given (the kit): a key of the classes, and a mark of its class in each cell. */
  classNames?: readonly string[] | undefined;
}) {
  const [active, setActive] = useState<number | null>(null);
  useEffect(() => setActive(null), [graph, dataset]);

  const n = data?.cells.length ?? 0;
  const numbers = n <= NUMBERS_MAX;
  const cur = data && active !== null ? data.cells[active] : undefined;
  const size = numbers ? '34px' : '9px';
  const marked = classNames && data?.cells.some((c) => c.cls >= 0) ? classNames : null;
  // The kit's numbered cells widen (to at most 64 px) to use the room a lesson gives them.
  const wide = classNames !== undefined && numbers;
  const classOf = (cls: number): string => (marked && cls >= 0 ? (marked[cls] ?? '') : '');
  return (
    <div className={styles.panel} data-testid="example-strip">
      <div className={styles.head} data-panel-head="">
        <span className={styles.title}>{title}</span>
        {data && (
          <span className={own.legend}>
            {data.mode === 'prob' ? 'p of what happened' : 'loss per example'}
          </span>
        )}
        {cur && active !== null && (
          <span className={own.read} data-testid="example-read">
            #{active + 1} {classOf(cur.cls)} {format(cur.value)}
          </span>
        )}
      </div>
      {marked && (
        <div className={own.key} data-testid="example-key">
          {marked.map((name, c) => (
            <span key={name}>
              <span aria-hidden="true">{MARKS[c % 6]}</span>
              <span className={own.swatch} style={{ background: colorOf(c) }} />
              {name}
            </span>
          ))}
        </div>
      )}
      {!data || n === 0 ? (
        <div className={own.note} data-testid="example-none">
          The score is not a plain average over the examples, so there is no value per example.
        </div>
      ) : (
        <div className={own.body}>
          <div
            className={wide ? `${own.grid} ${own.wide}` : own.grid}
            data-testid="example-grid"
            style={
              {
                '--cell': size,
                '--cell-h': marked && numbers ? '46px' : size,
                maxWidth: wide ? `${n * 64}px` : undefined,
              } as CSSProperties
            }
            onPointerLeave={(e) => {
              if (e.pointerType === 'mouse') setActive(null); // a tap keeps its value shown
            }}
            onPointerMove={(e) => {
              // Sliding a finger (or the mouse) across the cells reads each in turn.
              const el = document.elementFromPoint(e.clientX, e.clientY);
              const i = el?.closest('[data-i]')?.getAttribute('data-i');
              if (i != null) setActive(Number(i));
            }}
          >
            {data.cells.map((c, i) => {
              const color = colorOf(c.cls);
              const of = classOf(c.cls);
              return (
                <div
                  key={i}
                  className={own.cell}
                  data-testid="example-cell"
                  data-i={i}
                  data-value={c.value}
                  title={of ? `${of}: ${format(c.value)}` : format(c.value)}
                  onPointerEnter={() => setActive(i)}
                  onPointerDown={(e) => {
                    (e.target as Element).releasePointerCapture?.(e.pointerId); // touch captures
                    setActive(i);
                  }}
                >
                  <div
                    className={own.fill}
                    style={
                      data.mode === 'prob'
                        ? { height: `${c.frac * 100}%`, background: color, opacity: 0.8 }
                        : { height: '100%', background: color, opacity: 0.1 + 0.8 * c.frac }
                    }
                  />
                  {marked && c.cls >= 0 && (
                    <span
                      className={numbers ? own.mark : own.markSmall}
                      data-testid="example-mark"
                      role="img"
                      aria-label={of}
                    >
                      {MARKS[c.cls % 6]}
                    </span>
                  )}
                  {numbers && (
                    <span className={marked ? `${own.num} ${own.numLow}` : own.num}>
                      {format(c.value)}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
