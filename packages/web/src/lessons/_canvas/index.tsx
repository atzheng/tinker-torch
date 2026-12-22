import { Dial, Loss, ModelCanvas, Split, Stack, defineLesson } from '../kit/index.js';
import model from './model.json';

/** Development only: the graph beside a dial. */
function View() {
  return (
    <Split sizes={[2, 1]}>
      <ModelCanvas />
      <Stack sizes={['auto', 'auto']}>
        <Loss />
        <Dial param="bias" min={0} max={1} />
        <Dial param="nothing" min={0} max={1} />
      </Stack>
    </Split>
  );
}

export default defineLesson({ slug: '_canvas', title: 'Canvas lesson', model, view: View });
