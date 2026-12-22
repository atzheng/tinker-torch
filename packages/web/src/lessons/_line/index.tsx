import { Loss, LossCurve, NumberLine, Split, Stack, defineLesson } from '../kit/index.js';
import model from './model.json';

/** The NumberLine with a loss beside it, for development (see `registry.ts`). */
function View() {
  return (
    <Split sizes={[3, 2]}>
      <NumberLine
        param="bias"
        min={15}
        max={55}
        step={0.1}
        misses
        title="Deliveries"
        label="Delivery time (minutes)"
      />
      <Stack sizes={['auto', 1]}>
        <Loss />
        <LossCurve param="bias" range={[15, 55]} exploredOnly />
      </Stack>
    </Split>
  );
}

export default defineLesson({
  slug: '_line',
  title: 'Number line',
  model,
  view: View,
  answer: { param: 'bias', value: 32, tol: 0.05 },
});
