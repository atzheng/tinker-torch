# Writing a lesson

A lesson is one page for one slide exercise, at `#/lesson/<slug>`. It has a model (`model.json`) and a React view (`index.tsx`). You do not need to read the app's source or `CONTRACTS.md`.

## Lesson or preset?

Write a React lesson when the page needs its own arrangement, with only a few big controls. If the normal app page is enough (graph, palette, training buttons, numbered steps), write a preset: a JSON file like `packages/web/src/presets/lecture1-stage0.json`. A student or teacher opens it with File, then Load. Bundling it into the app is an app change, not a lesson.

## Files

```
packages/web/src/lessons/<slug>/
  index.tsx    export default defineLesson({...})
  model.json   the model, data and names
```

Adding the folder is enough to register it. The slug is lower case letters, digits and hyphens, and equals the `slug` field.

## Example: `l1-dial`

The exercise: ten deliveries, three late. Find by hand the probability of being late with the smallest training loss.

`index.tsx`:

```tsx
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
```

`model.json`:

```json
{
  "kind": "tinker",
  "version": 2,
  "title": "Find the best prediction by hand",
  "locked": ["bias", "y", "err", "loss"],
  "names": {
    "bias": {
      "symbol": "\\ph(\\text{late})"
    },
    "loss": {
      "title": "Training loss"
    }
  },
  "macros": {
    "\\ph": "{\\color{#699C52}\\hat p}"
  },
  "graph": {
    "version": 2,
    "nodes": [
      {
        "id": "bias",
        "type": "bias"
      },
      {
        "id": "y",
        "type": "target"
      },
      {
        "id": "err",
        "type": "log_loss"
      },
      {
        "id": "loss",
        "type": "mean"
      }
    ],
    "edges": [
      ["bias", "err.pred"],
      ["y", "err.target"],
      ["err", "loss"]
    ],
    "predictions": ["bias"],
    "loss": "loss",
    "data": {
      "set": "delivery_late",
      "n": 10,
      "noise": 0.3,
      "val": 0,
      "seed": 239,
      "standardize": false
    },
    "train": {
      "optimizer": "sgd",
      "lr": 0.15,
      "batch": "full",
      "seed": 11
    }
  },
  "params": {
    "bias": 0.5
  }
}
```

## Kit

Import only `react`, files in your own folder, and `../kit/index.js`. Lint enforces this. Props are documented in the TSDoc in `packages/web/src/lessons/kit/`.

| Name | Use |
| --- | --- |
| `defineLesson` | declares `slug`, `title`, `model`, `view`, `answer` |
| `Split`, `Stack` | cells side by side, or one above the other; `sizes` are shares or `'auto'` |
| `Dial` | slider for one Weight or Bias: `param`, `min`, `max`, `step` |
| `NumberLine` | the target values as dots, and the prediction (one Bias) as a line to drag: `param`, `min`, `max`, `step`, `misses` (`true`, or `'arcs'` for squared error), `title`, `label` (axis, with units) |
| `Loss` | large training loss; `mode` is `mean`, `total` or `likelihood` |
| `LossCurve` | loss against one `param`: `range`, `exploredOnly`, `tangent`, `title` |
| `Examples` | one cell per training example |
| `ModelCanvas` | the model drawn as a graph; give it room |
| `Swap` | radio buttons that choose which piece feeds an input, such as squared or absolute error: `into`, `options` of `{ from, label }`, `title`. Every `from` piece is in the model; only the chosen one is wired to `into`. Lock `into`: the control still rewires it |
| `EditButtons` | Undo, Redo and Reset buttons for touch screens; Reset puts the model and start values back as the lesson opened, and can be undone. `undo`, `redo`, `reset`: `false` leaves one out |
| `useParam(id)` | `{ value, set, problem }` for one parameter |
| `useLoss()` | the mean training loss, or `undefined` |

## The model file

Start from `l1-dial`, or copy the `graph` of a preset in `packages/web/src/presets/`: `intercept-mean.json` (one number, squared error), `intercept-prob.json` (a probability through a sigmoid), `linear.json` (a line), `scalar.json` (separate weights and a bias).

- `kind`, `version`, `title`: keep `kind` and `version`; change the title.
- `graph.nodes`: the pieces, each with an `id` and a `type`. In `l1-dial`, `bias` is the one number (the predicted probability), `y` the observed label, `err` the log loss of each row and `loss` their mean.
- `graph.edges`: wires `[from, to]`. A piece with two inputs names the port: `err.pred`, `err.target`, `diff.a`.
- `graph.predictions` is the piece that predicts; `graph.loss` is the final loss.
- `graph.data`: `set` is the dataset, `n` the rows (at least 10), `seed` picks the rows, `val` the validation share (0: all rows train). `noise` is ignored by `delivery_late`.
- `graph.train`: required, though a lesson has no training buttons. Without `params`, its `seed` draws the start values.
- `params`: start values by node id, a number for a Weight (type `scalew`) or Bias (type `bias`). Do not start at the answer.
- `locked`: ids a student cannot delete, rewire or reconfigure. A Dial still sets the value. It matters with `ModelCanvas`.
- `names`: by node id, `symbol` (TeX, no `$`) and/or `title` (plain text). They replace the default name on the Dial, curve and canvas. The loss piece's title is the `Loss` heading.
- `macros`: TeX shortcuts for the slide's notation and colours. In JSON write `\\ph`; in a JSX attribute such as `title="$\ph$"` write `\ph`.

Piece types and their ports are in `packages/core/src/registry.ts`. Datasets are in `packages/core/src/data/sets.ts`; the delivery story is described in `docs/datasets.md`. The script below lists both, with each piece's input ports.

## Data that matches the slide

If the slide shows rows, the page must show those rows. Paste this in a shell at the repository root (after `pnpm install`). Edit `data` and the condition on `y`.

```sh
node --input-type=module <<'EOF'
import { createRequire } from 'node:module';
const require = createRequire(process.cwd() + '/packages/web/package.json');
const { createServer } = await import(require.resolve('vite'));
const vite = await createServer({
  configFile: false,
  logLevel: 'silent',
  server: { middlewareMode: true, ws: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
const { sample, SETS, CORE_PIECES } = await vite.ssrLoadModule('/packages/core/src/index.ts');

console.log('datasets:', Object.keys(SETS).join(' '));
console.log('pieces:', Object.entries(CORE_PIECES).map(([t, p]) => `${t}(${p.inputPorts})`).join(' '));

// The "data" object of model.json.
const data = { set: 'delivery_late', n: 10, noise: 0.3, val: 0, seed: 239, standardize: false };
const d = sample(data);
for (let i = 0; i < d.nTrain; i++) {
  const x = d.xTrain.slice(i * d.info.columns.length, (i + 1) * d.info.columns.length);
  console.log(i + 1, [...x].map((v) => +v.toFixed(2)).join('  '), '-> y =', d.yTrain[i]);
}

// The first seeds whose targets match the slide: here late (y = 1) on rows 2, 5 and 9 only.
const found = [];
for (let seed = 0; seed < 100000 && found.length < 5; seed++) {
  const y = sample({ ...data, seed }).yTrain;
  if (y.every((v, i) => v === ([2, 5, 9].includes(i + 1) ? 1 : 0))) found.push(seed);
}
console.log('matching seeds:', found.join(' ') || 'none');
await vite.close();
EOF
```

It prints `x1`, `x2`, ... and the target of each training row, then seeds that match. For `l1-dial`, seed 239 is late on rows 2, 5 and 9.

If no seed can give the slide's numbers (exact measurements), set `graph.data.set` to `"csv"` and add a top-level field to `model.json`:

```json
"csv": { "kind": "regression", "features": ["distance (km)"], "target": "minutes", "x": [[1], [2]], "y": [15, 19] }
```

Give at least 10 rows. A `binary` kind also needs `"classes": ["on time", "late"]` and labels 0 or 1. The rows are shuffled by `seed`, so the page does not keep the slide's order. If order matters, stop and report it.

## Rules

- No instructions, hints or lesson text on the page. The steps stay on the slide. Only labels and titles.
- Use the slide's names exactly, through `names`, `macros` and `title` props. `$...$` maths works only in kit titles and names.
- Do not give the answer away: `exploredOnly` draws only the part of the curve the student has visited.
- Let the student land on the answer: the Dial's `step` and range must include it.
- The page is one screen (1280x720 laptop, 1024x768 touch tablet, light and dark) and never scrolls.

## When the kit lacks something

Stop and report it: what the slide needs, and what is missing. File an issue if you may. Do not import app internals, copy their code, disable lint or fake it with your own widget.

## Workflow

1. `pnpm install`, then `pnpm lesson list` shows the lessons.
2. Write the two files.
3. Run `pnpm dev` and open `http://localhost:5173/#/lesson/<slug>`.
4. Run `pnpm lesson check <slug>`. It needs Chrome (`CHROME_PATH` if it is elsewhere).
5. Open all four screenshots it lists and look at them.

Reading the check output:

- `ok` passed; `FAIL` gives a reason and where. `SKIP ... not checked` is **not** a pass, even though the run can still exit 0. Exit code 2 means no Chrome.
- `answer: { param, value, tol }` checks that the loss is smallest at `value` (compared with its neighbours). It needs a `Dial` or `NumberLine` for `param`.
- `answer: { loss, tol }` only checks that this loss can be reached.
- Without `answer`, nothing confirms the exercise works. Give one.
- With a `Swap`, `answer` is for the loss the lesson opens with. The check tries each option and goes back.
- It does not detect overlap or most clipping. Only the screenshots show that.
