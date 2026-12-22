import { ExampleStripView, useExampleData } from '../../results/ExampleStrip.js';
import { formatCell } from '../../results/exampleStripModel.js';
import { TexText } from '../../tex/Tex.js';
import { useBoundaryFix } from './hooks.js';
import styles from './kit.module.css';

/**
 * Props of `Examples`.
 *
 * @example { title: 'Deliveries' }
 */
export type ExamplesProps = {
  /** Heading, with `$...$` for maths. Default "Examples". */
  title?: string;
};

const format = (v: number): string =>
  Number.isNaN(v) ? '—' : v === Infinity ? '∞' : formatCell(v);

/**
 * One cell per training example, in order, coloured by what happened. For a log loss a cell shows
 * the probability the model gave to what happened; for other losses, the loss of the example.
 * For a data set with classes, a key names them and each cell carries its class's mark.
 *
 * @example <Examples title="Deliveries" />
 */
export function Examples({ title = 'Examples' }: ExamplesProps) {
  const fix = useBoundaryFix();
  const data = useExampleData(fix);
  return (
    <div className={styles.fill}>
      <ExampleStripView
        {...data}
        title={<TexText>{title}</TexText>}
        format={format}
        classNames={data.dataset.info.classNames}
      />
    </div>
  );
}
