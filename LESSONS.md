# Writing a lesson

A lesson is one page for one slide exercise, at `#/lesson/<slug>`: a model (`model.json`) and a React view (`index.tsx`). You do not need the app's source.

## Lesson or preset?

A lesson is its own arrangement with a few big controls. If the normal app page is enough (graph, palette, training, numbered steps), write a preset instead: JSON like `packages/web/src/presets/lecture1-stage0.json`, opened with File, then Load.

## Files

```
packages/web/src/lessons/<slug>/
  index.tsx    export default defineLesson({...})
  model.json   the model, data and names
```

Adding the folder registers it. The slug is lower case letters, digits and hyphens, and equals the `slug` field.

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

Import only `react`, files in your own folder, and `../kit/index.js` (lint enforces this). Props: TSDoc in `lessons/kit/`. Examples to copy: `lessons/_line` (NumberLine) and `lessons/_swap` (Swap, inline CSV).

| Name | Use |
| --- | --- |
| `defineLesson` | declares `slug`, `title`, `model`, `view`, `answer` |
| `Split`, `Stack` | cells side by side, or one above the other; `sizes` are shares or `'auto'` (the size of the content). Nesting works, but inside an `'auto'` cell the shares along that direction are ignored, and a part that fills its cell (`NumberLine`, `LossCurve`, `ModelCanvas`, `Examples`) gets only a small minimum size |
| `Dial` | slider for one Weight or Bias: `param`, `min`, `max` (within -100 to 100), `step` |
| `NumberLine` | every target value as a dot, and the prediction as a line to drag: `param`, `min`, `max` (within -100 to 100, containing every target), `step`, `misses` (`true`, or `'arcs'`: arcs too, only while the loss is squared error), `title`, `label` (axis, with units). The prediction must be one Bias (no sigmoid), the target a number |
| `Loss` | large training loss; `mode` is `mean`, `total` or `likelihood` |
| `LossCurve` | loss against one `param`: `range`, `exploredOnly`, `tangent`, `title`. `underNumberLine`: same x axis as the `NumberLine` above (same `Stack`; `range` = its `min`, `max`) |
| `Examples` | one cell per training row: its loss, or for log loss the probability of what happened. **Never the target value**; `NumberLine` shows those |
| `ModelCanvas` | the model drawn as a graph (see below); give it room |
| `Swap` | radio buttons that choose which piece feeds an input, such as squared or absolute error: `into`, `options` of `{ from, label }`, `title`. Every `from` piece is in the model; only the chosen one is wired to `into`. Lock `into` and every `from` piece, or a student with a `ModelCanvas` can rewire one and break the control (Swap ignores locks) |
| `EditButtons` | Undo, Redo and Reset buttons for touch screens; Reset puts the model and start values back as the lesson opened, and can be undone. `undo`, `redo`, `reset`: `false` leaves one out |
| `useParam(id)` | `{ value, set, problem }` for one parameter |
| `useLoss()` | the mean training loss, or `undefined` |

On a `ModelCanvas` a student can:

- move pieces, and tap one to see it, change its settings or value, or mark it as the prediction or the loss;
- drag from an output dot to an input to wire or rewire;
- delete any piece or wire no lock protects. Lock every piece from the target to the loss unless changing it is the exercise.

They cannot add pieces, so put every piece they may need in `model.json`. A piece that feeds nothing is allowed: it is drawn dashed, reads "not connected" and does not affect the loss.

## The model file

Start from `l1-dial`, or copy the `graph` of a preset in `packages/web/src/presets/`: `intercept-mean` (one number, squared error), `intercept-prob` (a probability), `linear` (a line), `scalar` (separate weights and bias).

- `kind`, `version`, `title`: keep the first two; change the title.
- `graph.nodes`: the pieces, each with an `id` and a `type`. In `l1-dial`: the predicted probability, the label, each row's log loss and their mean.
- `graph.edges`: wires `[from, to]`. A piece with two inputs names the port: `err.pred`, `diff.a`.
- `graph.predictions` is the piece that predicts; `graph.loss` is the final loss.
- `graph.data`: `set` is the dataset, `n` the rows (at least 10), `seed` picks the rows, `val` the validation share (0: all rows train). `delivery_late` ignores `noise`.
- `graph.train`: required, though unused by buttons. Without `params`, its `seed` draws the start values.
- `params`: start values by node id, a number for a Weight (type `scalew`) or Bias (type `bias`). Do not start at the answer.
- `locked`: protects a piece's settings and the wires **into** it. A student can still wire **from** it. Neither it nor a piece feeding it can be deleted. `Dial`, `NumberLine` and `Swap` still work.
- `names`: by node id, `symbol` (TeX, no `$`) and/or `title` (plain text). They rename the piece everywhere; the loss piece's title is the `Loss` heading.
- `macros`: TeX shortcuts for the slide's notation and colours. In JSON write `\\ph`; in a JSX attribute such as `title="$\ph$"` write `\ph`.

The script below lists piece types (with ports) and datasets. `docs/datasets.md` tells the delivery story.

## Data that matches the slide

If the slide shows rows, the lesson must use them. Edit `data` and the condition on `y`, and run this at the repository root (after `pnpm install`).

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

It prints each row, then the matching seeds.

If no seed gives the slide's numbers (exact measurements), set `graph.data.set` to `"csv"` and add a top-level field to `model.json`:

```json
"csv": { "kind": "regression", "features": ["delivery"], "target": "minutes", "x": [[1], [2]], "y": [15, 19] }
```

- Give at least 10 rows. A `binary` kind also needs `"classes": ["on time", "late"]` and labels 0 or 1.
- `features` cannot be empty. If the model uses no input, add a dummy column, as here (row numbers). The model ignores it.
- Rows are shuffled by `seed`. If the slide refers to rows by position or number (`Examples` cells follow the shuffled order), stop and report it. A `NumberLine` does not care.

## Rules

- No instructions, hints or lesson text on the page. The steps stay on the slide. Only labels and titles.
- Use the slide's names exactly (`names`, `macros`, `title`). If it shows no symbols, take those of the slides around it; if you lack them, ask. `$...$` maths works only in kit titles and names.
- Do not give the answer away: `exploredOnly` draws only the part of the curve the student has visited.
- Let the student land on the answer: the Dial's `step` and range must include it.
- The page is one screen (1280x720 laptop, 1024x768 touch tablet, light and dark) and never scrolls.

## When the kit lacks something

Every step of the slide needs a visible control or value on the page. If one has none, or the kit cannot do what the slide asks, **stop**. Do not work around it: no app internals, copied code, disabled lint or own widget. Report the gap: what the slide needs, and which part comes closest.

## Workflow

1. `pnpm install`; `pnpm lesson list` shows the lessons.
2. Write the two files.
3. `pnpm dev`, then open `http://localhost:5173/#/lesson/<slug>`.
4. `pnpm lesson check <slug>` (needs Chrome; `CHROME_PATH` if elsewhere).
5. Look at all four screenshots it lists.

Reading the check output:

- `ok` passed; `FAIL` says why. `SKIP ... not checked` is **not** a pass, though the run can exit 0. Exit code 2: no Chrome.
- `answer: { param, value, tol }` checks that the loss is smallest at `value` (compared with its neighbours). It needs a `Dial` or `NumberLine` for `param`.
- `answer: { loss, tol }` only checks that this loss can be reached.
- Without `answer`, nothing confirms the exercise works. Give one.
- With a `Swap`, `answer` is for the loss the lesson opens with. The check tries each option and goes back.
- It misses overlap and most clipping; only screenshots show those.
