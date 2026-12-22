/* global window, document, requestAnimationFrame, URL, setTimeout */
// The browser half of `pnpm lesson check`: open the lesson in Chrome, watch for errors and page
// scroll, take the screenshots and check the answer. Functions given to `evaluate` run in the page.
import { join } from 'node:path';
import { judgeMinimum, neighbourDistance, num, oneLine, searchLoss } from './pure.mjs';

export const VIEWS = [
  { name: 'laptop-light', width: 1280, height: 720, colorScheme: 'light', hasTouch: false },
  { name: 'laptop-dark', width: 1280, height: 720, colorScheme: 'dark', hasTouch: false },
  { name: 'tablet-light', width: 1024, height: 768, colorScheme: 'light', hasTouch: true },
  { name: 'tablet-dark', width: 1024, height: 768, colorScheme: 'dark', hasTouch: true },
];

const READY_MS = 20_000;
/** The message without React's format marks and without the stack. */
const consoleText = (text) => oneLine(text.replace(/%[osdifcO]/g, '').split(/\n\s+at /)[0], 200);

const local = (url) => /^(data|blob|about):/.test(url) || new URL(url).hostname === '127.0.0.1';

async function openContext(browser, view) {
  const context = await browser.newContext({
    viewport: { width: view.width, height: view.height },
    colorScheme: view.colorScheme,
    hasTouch: view.hasTouch,
    serviceWorkers: 'block',
  });
  context.setDefaultTimeout(READY_MS);
  return context;
}

/** Waits for the lesson to be ready (null), or returns the sentence it shows instead. */
async function waitReady(page) {
  const handle = await page.waitForFunction(() => {
    const message = document.querySelector('[data-testid="lesson-message"] p')?.textContent;
    if (message) return { message };
    const store = window.__tinker?.store?.getState();
    if (store?.engineStatus === 'error') return { message: 'the training engine did not load' };
    if (!document.querySelector('[data-testid="lesson"]') || !store) return null;
    // Still loading: the page has a status line and no lesson view yet.
    if (store.engineStatus !== 'ready' || !store.host) return null;
    if (document.querySelector('[data-testid="lesson"] > [role="status"]')) return null;
    return { message: null };
  });
  const { message } = await handle.jsonValue();
  return message;
}

const settle = (page) =>
  page.evaluate(async () => {
    await document.fonts.ready;
    await new Promise((done) => setTimeout(done, 500));
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
  });

/**
 * Page scroll in either direction, and content cut off by the lesson page (it hides its overflow,
 * so nothing would scroll). Parts that scroll inside themselves do not count.
 */
const overflow = (page) =>
  page.evaluate(() => {
    const out = [];
    const boxes = [document.documentElement, document.querySelector('[data-testid="lesson"]')];
    for (const [axis, size, client] of [
      ['horizontal', 'scrollWidth', 'clientWidth'],
      ['vertical', 'scrollHeight', 'clientHeight'],
    ]) {
      const worst = Math.max(...boxes.map((b) => (b ? b[size] - b[client] : 0)));
      if (worst > 1) out.push(`${axis} page overflow of ${worst}px`);
    }
    return out;
  });

const kitProblems = (page) => page.locator('[data-testid="kit-problem"]').allTextContents();

// --- the answer ---

const dialTrack = (page, param) =>
  page.locator(`[data-testid="dial"][data-param="${param}"] [data-testid="dial-track"]`).first();

const dialNow = async (track) => Number(await track.getAttribute('aria-valuenow'));

/** The range and step of a Dial, found as a student would: Home, then one arrow. Null: disabled. */
async function probeDial(page, param) {
  const track = dialTrack(page, param);
  if ((await track.count()) === 0 || !(await track.isVisible())) return null;
  if ((await track.getAttribute('aria-disabled')) === 'true') return null;
  const [min, max] = await Promise.all(
    ['aria-valuemin', 'aria-valuemax'].map(async (a) => Number(await track.getAttribute(a))),
  );
  const start = await dialNow(track);
  await track.focus();
  await track.press('Home');
  await track.press('ArrowRight');
  const step = Number(((await dialNow(track)) - min).toPrecision(12));
  await track.blur();
  return { param, track, min, max, step, start };
}

/** Sets the Dial to the value nearest `target` with its keyboard; returns what it then shows. */
async function driveDial({ track, max, step }, target) {
  await track.focus();
  await track.press('Home');
  let v = await dialNow(track);
  const walk = async (key, wanted) => {
    for (let i = 0; i < 2000 && wanted(v); i++) {
      await track.press(key);
      const next = await dialNow(track);
      if (next === v) return;
      v = next;
    }
  };
  await walk('PageUp', (x) => x + 10 * step <= target + step * 1e-6);
  await walk('ArrowRight', (x) => x < target - step / 2 && x < max);
  await track.blur();
  return v;
}

/** The parameters of the model: the ids of its Weight and Bias pieces, with the value of each. */
const modelParams = (page) =>
  page.evaluate(() => {
    const s = window.__tinker.store.getState();
    return Object.fromEntries(
      s.graph.nodes
        .filter((n) => n.type === 'bias' || n.type === 'scalew')
        .map((n) => [n.id, (s.host[n.id]?.b ?? s.host[n.id]?.W)?.[0]]),
    );
  });

/** Writes parameters straight into the model and reads the mean training loss. */
const lossAt = (page, values) =>
  page.evaluate((values) => {
    const store = window.__tinker.store;
    for (const [id, v] of Object.entries(values)) {
      const key = store.getState().host[id].b ? 'b' : 'W';
      if (!store.getState().writeParams(id, { [key]: Float32Array.of(v) })) {
        throw new Error(`could not set ${id}`);
      }
    }
    const s = store.getState();
    if (s.liveLoss?.train != null) return s.liveLoss.train;
    // Not finite: an example with probability 0 makes it Infinity.
    const losses = s.exampleLosses('train');
    return losses ? losses.reduce((a, b) => a + b, 0) / losses.length : NaN;
  }, values);

const shownValue = (page, id) => modelParams(page).then((p) => p[id]);

async function checkParamAnswer(page, answer) {
  const { param, value, tol } = answer;
  const params = await modelParams(page);
  if (!(param in params)) {
    return {
      ok: false,
      reason: `answer.param "${param}" is not a Weight or Bias piece of the model`,
    };
  }
  let how = 'written into the model (the page has no Dial for it)';
  const hasDial = (await dialTrack(page, param).count()) > 0;
  if (hasDial) {
    const dial = await probeDial(page, param);
    if (!dial) return { ok: false, reason: `the Dial for ${param} is hidden or disabled` };
    if (value < dial.min - tol || value > dial.max + tol) {
      return {
        ok: false,
        reason: `the Dial for ${param} goes from ${num(dial.min)} to ${num(dial.max)} and cannot reach ${num(value)}`,
      };
    }
    const reached = await driveDial(dial, value);
    if (Math.abs(reached - value) > tol + 1e-9) {
      return {
        ok: false,
        reason: `the Dial for ${param} cannot be set within ${num(tol)} of ${num(value)} (nearest ${num(reached)})`,
      };
    }
    const stored = await shownValue(page, param);
    if (Math.abs(stored - reached) > Math.max(1e-6, dial.step / 2)) {
      return { ok: false, reason: `the Dial shows ${num(reached)} but ${param} is ${num(stored)}` };
    }
    how = `set to ${num(reached)} with the Dial's keyboard`;
  }
  const d = neighbourDistance(answer);
  const beside = [
    await lossAt(page, { [param]: value - d }),
    await lossAt(page, { [param]: value + d }),
  ];
  const at = await lossAt(page, { [param]: value });
  const judged = judgeMinimum(answer, at, beside);
  return { ok: judged.ok, reason: judged.ok ? `${param} ${how}; ${judged.reason}` : judged.reason };
}

async function checkLossAnswer(page, { loss, tol }) {
  const params = await modelParams(page);
  const dials = [];
  for (const id of Object.keys(params)) {
    const dial = await probeDial(page, id);
    if (dial) dials.push(dial);
  }
  if (dials.length === 0) {
    return {
      ok: null,
      reason: 'a loss answer needs a Dial on the page to reach it, and there is none',
    };
  }
  await lossAt(page, Object.fromEntries(dials.map((d) => [d.param, d.start])));
  const found = await searchLoss((v) => lossAt(page, v), dials, loss, tol);
  for (const dial of dials) await driveDial(dial, found.values[dial.param]);
  const shown = await lossAt(page, {});
  const at = dials.map((d) => `${d.param}=${num(found.values[d.param])}`).join(', ');
  if (shown === loss || Math.abs(shown - loss) <= tol) {
    return {
      ok: true,
      reason: `loss ${num(shown)} (declared ${num(loss)}) at ${at}, set with the Dials' keyboard`,
    };
  }
  return {
    ok: false,
    reason: `no Dial setting found with loss within ${num(tol)} of ${num(loss)} (closest ${num(shown)} at ${at})`,
  };
}

// --- one view ---

/**
 * Opens the lesson in one viewport and theme. `problem(text)` is called for everything wrong;
 * with `answer`, the answer is checked after the screenshot and its verdict returned.
 */
async function checkView(browser, view, { url, dir, answer, problem, stage }) {
  const context = await openContext(browser, view);
  const result = { shot: null, answer: null, loaded: false };
  try {
    await context.route('**/*', (route) => {
      const target = route.request().url();
      if (local(target)) return route.continue();
      problem(`blocked a request to ${oneLine(target, 120)} (only localhost is allowed)`);
      return route.abort('blockedbyclient');
    });
    await context.routeWebSocket(
      (u) => u.hostname !== '127.0.0.1',
      (ws) => {
        problem(`blocked a connection to ${oneLine(ws.url(), 120)} (only localhost is allowed)`);
        ws.close();
      },
    );
    const page = await context.newPage();
    page.on('console', (m) => {
      // Chrome's own line about a failed load repeats what `requestfailed` and `response` say.
      if (m.type() === 'error' && !m.text().startsWith('Failed to load resource')) {
        problem(`console error: ${consoleText(m.text())}`);
      }
    });
    page.on('pageerror', (e) => problem(`page error: ${oneLine(e.message, 200)}`));
    page.on('requestfailed', (r) => {
      const why = r.failure()?.errorText ?? '';
      if (local(r.url()) && !why.includes('ERR_ABORTED')) {
        problem(`request failed: ${oneLine(r.url(), 150)} ${why}`);
      }
    });
    page.on('response', (r) => {
      if (r.status() >= 400) problem(`request failed: HTTP ${r.status()} ${oneLine(r.url(), 150)}`);
    });

    stage(`loading ${view.name}`);
    await page.goto(url);
    let message;
    try {
      message = await waitReady(page);
    } catch (e) {
      if (e.name !== 'TimeoutError') throw e;
      message = `not ready after ${READY_MS / 1000} s`;
    }
    await settle(page);
    if (message) problem(`the page shows "${oneLine(message)}"`);
    else result.loaded = true;
    for (const text of await kitProblems(page)) problem(`the page shows "${oneLine(text)}"`);
    for (const text of await overflow(page)) problem(text);
    result.shot = join(dir, `${view.name}.png`);
    await page.screenshot({ path: result.shot });

    if (answer && result.loaded) {
      stage('checking the answer');
      try {
        result.answer = await ('param' in answer ? checkParamAnswer : checkLossAnswer)(
          page,
          answer,
        );
      } catch (e) {
        result.answer = { ok: false, reason: `the check stopped: ${oneLine(e.message, 200)}` };
      }
      await settle(page);
      for (const text of await overflow(page)) problem(`${text} after setting the answer`);
      for (const text of await kitProblems(page)) problem(`the page shows "${oneLine(text)}"`);
    }
  } finally {
    await context.close().catch(() => {});
  }
  return result;
}

/**
 * All views at once in one browser; the first also checks the answer. Returns the screenshot
 * paths, the problems (each with the views it was seen in) and the answer's verdict.
 */
export async function checkInBrowser(browser, { url, dir, answer, stage }) {
  const seen = new Map();
  const problemIn = (view) => (text) => {
    if (!seen.has(text)) seen.set(text, new Set());
    seen.get(text).add(view);
  };
  // One throwaway load first, so that Vite transforms (and may re-bundle) once, not four times.
  stage('warming up the dev server');
  const warm = await openContext(browser, VIEWS[0]);
  try {
    await warm.route('**/*', (r) => (local(r.request().url()) ? r.continue() : r.abort()));
    const page = await warm.newPage();
    await page.goto(url);
    await waitReady(page).catch(() => {});
  } finally {
    await warm.close().catch(() => {});
  }
  const results = await Promise.all(
    VIEWS.map((view, i) =>
      checkView(browser, view, {
        url,
        dir,
        answer: i === 0 ? answer : undefined,
        problem: problemIn(view.name),
        stage,
      }).catch((e) => {
        problemIn(view.name)(`the check stopped: ${oneLine(e.message, 200)}`);
        return { shot: null, answer: null, loaded: false };
      }),
    ),
  );
  return {
    shots: results.map((r) => r.shot).filter(Boolean),
    loaded: results.every((r) => r.loaded),
    answer: results[0].answer,
    problems: [...seen].map(([text, views]) => ({
      text,
      where: views.size === VIEWS.length ? 'all four views' : [...views].join(', '),
    })),
  };
}
