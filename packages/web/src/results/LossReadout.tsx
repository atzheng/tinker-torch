import type { LossMode } from '@tinker/core';
import { useUiLabel, useUiShown } from '../state/disclosure.js';
import { useStore } from '../state/store.js';
import { isMiniBatch } from '../state/trainSlice.js';
import { useShallow } from 'zustand/react/shallow';
import { currentLossMode, shownLossModes } from '../state/lossMode.js';
import { EM_DASH, lossReadout } from './readoutModel.js';
import { LossReadoutView } from './LossReadoutView.js';
import styles from './Results.module.css';

/** Large current train loss with the validation loss beside it, above the loss plot. */
function ModeButton({ m }: { m: LossMode }) {
  const label = useUiLabel(`loss-mode-${m}`, m);
  const mode = useStore((s) => currentLossMode(s));
  const setLossMode = useStore((s) => s.setLossMode);
  return (
    <button
      type="button"
      className={styles.readoutMode}
      aria-pressed={mode === m}
      aria-label={label}
      title={label}
      data-testid={`loss-mode-${m}`}
      onClick={() => setLossMode(m)}
    >
      {label}
    </button>
  );
}

export function LossReadout() {
  // Selectors return strings, so this re-renders only when a shown value changes.
  const text = useStore(
    useShallow((s) => {
      const r = lossReadout(
        s.history,
        isMiniBatch(s.graph.train.batch, s.dataset.nTrain),
        s.diverged,
        {
          live: s.liveLoss,
          stats: s.exampleStats,
          mode: currentLossMode(s),
          nTrain: s.dataset.nTrain,
          nVal: s.dataset.nVal,
        },
      );
      return [r.train, r.val] as const;
    }),
  );
  const [train, val] = text;
  const modes = useStore(useShallow((s) => shownLossModes(s)));
  const showVal = useUiShown('loss-val');
  const title = useUiLabel('loss-readout', '');
  const diverged = useStore((s) => s.diverged);
  const probIssue = useStore((s) => s.probIssue);
  // At a probability of exactly 0 or 1 there is still a score to show (Step alone is refused).
  const offRange = useStore((s) => s.probOffRange);
  return (
    <LossReadoutView
      title={title}
      diverged={diverged}
      probIssue={offRange || train === EM_DASH ? probIssue : null}
      train={train}
      val={showVal ? val : null}
      modes={
        modes.length > 1 && (
          <span className={styles.readoutModes} role="group" aria-label="Score">
            {modes.map((m) => (
              <ModeButton key={m} m={m} />
            ))}
          </span>
        )
      }
    />
  );
}
