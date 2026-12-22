import { Dial, Examples, Loss, LossCurve, Split, Stack, defineLesson } from '../kit/index.js';
import model from './model.json';

/** Lecture 1: one dial, ten deliveries, find the training loss's smallest value by hand. */
function View() {
  return (
    <Split sizes={[2, 3]}>
      <Stack sizes={['auto', 1]}>
        <Dial param="bias" min={0} max={1} step={0.01} />
        <Examples title="Deliveries" />
      </Stack>
      <Stack sizes={['auto', 1]}>
        <Loss />
        <LossCurve
          param="bias"
          range={[0, 1]}
          exploredOnly
          title="Training loss against $\ph(\text{late})$"
        />
      </Stack>
    </Split>
  );
}

export default defineLesson({
  slug: 'l1-dial',
  title: 'Find the best prediction by hand',
  model,
  view: View,
  answer: { param: 'bias', value: 0.3, tol: 0.005 },
});
