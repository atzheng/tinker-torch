/**
 * One hand edit at a time across the page: a second one would change the graph under the first and
 * end it. Whatever starts an edit first ends the one that is open, keeping it as its own undo step.
 */
let close: (() => void) | null = null;

export function endOpenEdit(): void {
  const c = close;
  close = null;
  c?.();
}

/** Registers the edit just begun; call the result when it ends by itself. */
export function claimOpenEdit(end: () => void): () => void {
  close = end;
  return () => {
    if (close === end) close = null;
  };
}
