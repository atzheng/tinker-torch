import {
  Dial,
  EditButtons,
  Examples,
  Loss,
  LossCurve,
  ModelCanvas,
  Split,
  Stack,
  Swap,
  defineLesson,
} from '../kit/index.js';
import model from './model.json';

/** Development only: swapping the loss of ten delivery times from squared to absolute error. */
function View() {
  return (
    <Split sizes={[3, 2]}>
      <Stack sizes={['auto', 'auto', 'auto', 'auto', 1]}>
        <EditButtons />
        <Dial param="bias" min={15} max={55} step={0.1} />
        <Swap
          title="Loss of each delivery"
          into="loss"
          options={[
            { from: 'err', label: 'Squared $(\\hat y - y)^2$' },
            { from: 'abs', label: 'Absolute $|\\hat y - y|$' },
          ]}
        />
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
  slug: '_swap',
  title: 'Swap the loss',
  model,
  view: View,
  answer: { param: 'bias', value: 32, tol: 0.05 },
});
