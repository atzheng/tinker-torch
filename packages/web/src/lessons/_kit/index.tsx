import {
  Dial,
  Examples,
  Loss,
  LossCurve,
  Split,
  Stack,
  defineLesson,
  useLoss,
  useParam,
} from '../kit/index.js';
import model from './model.json';

/** Every kit part on one page, for development (see `registry.ts`; `_canvas` shows ModelCanvas). */
function View() {
  const { value, set } = useParam('bias');
  const loss = useLoss();
  return (
    <Split>
      <Stack sizes={['auto', 'auto', 1]}>
        <h1>Kit parts</h1>
        <p>
          <button type="button" onClick={() => set(0.3)}>
            Set 0.3
          </button>{' '}
          useParam {value ?? '…'}, useLoss {loss?.toFixed(3) ?? '…'}
        </p>
        <Stack sizes={['auto', 1]}>
          <Dial param="bias" min={0} max={1} />
          <Examples />
        </Stack>
      </Stack>
      <Stack sizes={['auto', 1]}>
        <Loss />
        <LossCurve param="bias" range={[0, 1]} exploredOnly />
      </Stack>
    </Split>
  );
}

export default defineLesson({
  slug: '_kit',
  title: 'Kit parts',
  model,
  view: View,
});
