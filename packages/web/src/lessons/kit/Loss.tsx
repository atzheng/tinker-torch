import type { LossMode } from '@tinker/core';
import { LossReadoutView } from '../../results/LossReadoutView.js';
import { formatLoss } from '../../results/readoutModel.js';
import { plainMixed, useLossName } from '../../state/nodeNames.js';
import { useStore } from '../../state/store.js';
import { TexText } from '../../tex/Tex.js';
import { useLossValue } from './hooks.js';

/**
 * Props of `Loss`.
 *
 * @example { mode: 'total', title: 'Total surprise' }
 */
export type LossProps = {
  /** `mean` (default), `total` (n times the mean) or `likelihood` (log loss only). */
  mode?: LossMode;
  /** Heading, with `$...$` for maths. Default: the lesson's name for the loss piece, or "Loss". */
  title?: string;
};

/**
 * The training score of the current parameters, large. It follows a dragged Dial. An example with
 * probability 0 makes the mean and total "∞".
 *
 * @example <Loss mode="mean" title="Training loss" />
 */
export function Loss({ mode = 'mean', title }: LossProps) {
  const { value, problem, diverged } = useLossValue(mode);
  const macros = useStore((s) => s.preset?.macros);
  const lossName = useLossName();
  const heading = title ?? lossName ?? 'Loss';
  return (
    <LossReadoutView
      title={plainMixed(heading, macros)}
      heading={<TexText>{heading}</TexText>}
      train={value === Infinity ? '∞' : formatLoss(value)}
      val={null}
      hideSplit
      diverged={diverged}
      probIssue={value === null ? problem : null}
    />
  );
}
