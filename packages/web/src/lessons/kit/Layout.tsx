import { Children, type ReactNode } from 'react';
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
   * natural size and leaves the rest to the others.
   */
  sizes?: (number | 'auto')[];
};

function Cells({ children, sizes, className }: LayoutProps & { className: string | undefined }) {
  return (
    <div className={className}>
      {Children.toArray(children).map((child, i) => {
        const size = sizes?.[i] ?? 1;
        return (
          <div
            // toArray gives stable keys to the children; the cells follow their positions.
            key={i}
            className={styles.cell}
            style={{ flex: size === 'auto' ? '0 0 auto' : `${size} ${size} 0px` }}
          >
            {child}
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
  return <Cells {...props} className={styles.split} />;
}

/**
 * Children one above the other, filling the room. A child that does not fit scrolls in its cell.
 *
 * @example <Stack sizes={['auto', 1]}><Loss /><LossCurve param="bias" /></Stack>
 */
export function Stack(props: LayoutProps) {
  return <Cells {...props} className={styles.stack} />;
}
