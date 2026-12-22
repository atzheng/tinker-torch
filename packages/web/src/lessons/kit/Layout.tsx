import { Children, createContext, useContext, type ReactNode } from 'react';
import { useLayoutMode } from '../../layout/useLayoutMode.js';
import styles from './Layout.module.css';

/**
 * Props of `Split` and `Stack`.
 *
 * @example <Stack sizes={['auto', 1]}>...</Stack>
 */
export type LayoutProps = {
  children: ReactNode;
  /**
   * The share of the room for each child, in order (default 1 each). `'auto'` gives a child its
   * natural size and leaves the rest to the others. A `Split` or `Stack` inside it takes the size
   * of its content too: its own shares along that direction are ignored.
   */
  sizes?: (number | 'auto')[];
};

/** Which dimensions of the room come from the content (an `'auto'` cell): shares mean nothing. */
const Fits = createContext({ width: false, height: false });

/** A part that fills its cell has no width of its own: the least an `'auto'` cell gives it. */
const AUTO_MIN_WIDTH = 240;

function Cells({ children, sizes, kind }: LayoutProps & { kind: 'Split' | 'Stack' }) {
  const outer = useContext(Fits);
  const portrait = useLayoutMode() === 'portrait';
  const along = kind === 'Split' && !portrait ? 'width' : 'height';
  return (
    <div className={kind === 'Split' ? styles.split : styles.stack} data-kit={kind}>
      {Children.toArray(children).map((child, i) => {
        const size = sizes?.[i] ?? 1;
        const auto = size === 'auto' || outer[along];
        return (
          <div
            // toArray gives stable keys to the children; the cells follow their positions.
            key={i}
            className={styles.cell}
            data-testid="lesson-cell"
            style={{
              flex: size === 'auto' || outer[along] ? '0 0 auto' : `${size} ${size} 0px`,
              minWidth: auto && along === 'width' ? AUTO_MIN_WIDTH : undefined,
            }}
          >
            <Fits.Provider value={{ ...outer, [along]: auto }}>{child}</Fits.Provider>
          </div>
        );
      })}
    </div>
  );
}

/**
 * Children side by side, filling the room; one above the other in portrait. The page never
 * scrolls: a child that does not fit scrolls inside its own cell.
 *
 * @example <Split sizes={[2, 1]}><ModelCanvas /><Loss /></Split>
 */
export function Split(props: LayoutProps) {
  return <Cells {...props} kind="Split" />;
}

/**
 * Children one above the other, filling the room. A child that does not fit scrolls in its cell.
 *
 * @example <Stack sizes={['auto', 1]}><Loss /><LossCurve param="bias" /></Stack>
 */
export function Stack(props: LayoutProps) {
  return <Cells {...props} kind="Stack" />;
}
