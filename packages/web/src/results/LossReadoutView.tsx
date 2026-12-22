import type { ReactNode } from 'react';
import styles from './Results.module.css';

/** The drawing of a loss readout from its props: the app's readout and the lesson kit's `Loss`. */
export function LossReadoutView(p: {
  /** Plain text heading, also the group's accessible name; '' or absent: none. */
  title?: string;
  /** What to draw as the heading (default: `title`). */
  heading?: ReactNode;
  /** The score mode buttons. */
  modes?: ReactNode;
  train: string;
  /** Leave out the word "train" (one split, under a heading). */
  hideSplit?: boolean;
  /** null: no validation figure. */
  val: string | null;
  diverged: boolean;
  /** One sentence shown in place of the number. */
  probIssue: string | null;
}) {
  const { title, diverged, probIssue } = p;
  return (
    <div
      className={styles.readout}
      data-testid="loss-readout"
      role={title ? 'group' : undefined}
      aria-label={title || undefined}
    >
      {title && (
        <span className={styles.readoutLabel} data-testid="loss-readout-title">
          {p.heading ?? title}
        </span>
      )}
      {p.modes}
      <span className={styles.readoutGroup}>
        {!p.hideSplit && <span className={styles.readoutLabel}>train</span>}
        {diverged ? (
          <span className={`${styles.readoutDiverged} tk-issue`} data-testid="loss-readout-train">
            diverged
          </span>
        ) : probIssue ? (
          <span
            className={`${styles.readoutProb} tk-issue`}
            role="status"
            data-testid="loss-readout-prob"
          >
            {probIssue}
          </span>
        ) : (
          <span className={styles.readoutTrain} data-testid="loss-readout-train">
            {p.train}
          </span>
        )}
      </span>
      {p.val !== null && (
        <span className={styles.readoutGroup}>
          <span className={styles.readoutLabel}>val</span>
          <span className={styles.readoutVal} data-testid="loss-readout-val">
            {p.val}
          </span>
        </span>
      )}
    </div>
  );
}
