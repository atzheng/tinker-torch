import styles from './kit.module.css';

/** The one sentence a component shows instead of itself when the lesson asked for something wrong. */
export function Problem({ text }: { text: string }) {
  return (
    <p className={styles.problem} role="alert" data-testid="kit-problem">
      {text}
    </p>
  );
}
