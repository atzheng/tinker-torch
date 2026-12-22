import { Loss, LossCurve, NumberLine, Split, Stack, Swap, defineLesson } from '../kit/index.js';
import model from './model.json';

/** Lecture 1: drag one prediction over ten delivery times, under squared or absolute error. */
function View() {
  return (
    <Split sizes={[3, 1]}>
      <Stack sizes={[3, 2]}>
        <NumberLine
          param="bias"
          min={15}
          max={55}
          step={0.1}
          misses="arcs"
          title="Deliveries"
          label="Delivery time (minutes)"
        />
        <LossCurve
          param="bias"
          range={[15, 55]}
          exploredOnly
          underNumberLine
          title="Average loss against $\hat y$"
        />
      </Stack>
      <Stack sizes={['auto', 'auto']}>
        <Loss />
        <Swap
          title="Loss of each delivery"
          into="loss"
          options={[
            { from: 'err', label: 'Squared error $(\\hat y - y)^2$' },
            { from: 'abs', label: 'Absolute error $|\\hat y - y|$' },
          ]}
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
