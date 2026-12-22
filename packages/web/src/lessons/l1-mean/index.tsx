import {
  Dial,
  Examples,
  Loss,
  LossCurve,
  ModelCanvas,
  Split,
  Stack,
  defineLesson,
} from '../kit/index.js';
import model from './model.json';

/** Lecture 1: one number for ten delivery times. Rewire the average loss to Absolute to swap. */
function View() {
  return (
    <Split>
      <Stack sizes={['auto', 'auto', 1]}>
        <Dial param="bias" min={15} max={55} step={0.1} />
        <Examples title="Deliveries" />
        <ModelCanvas />
      </Stack>
      <Stack sizes={['auto', 1]}>
        <Loss />
        <LossCurve
          param="bias"
          range={[15, 55]}
          exploredOnly
          title="Average loss against $\hat y$"
        />
      </Stack>
    </Split>
  );
}

export default defineLesson({
  slug: 'l1-mean',
  title: 'Tinker: minimize mean squared error',
  model,
  view: View,
  answer: { param: 'bias', value: 32, tol: 0.05 },
});
