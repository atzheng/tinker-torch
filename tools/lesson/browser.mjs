/* global window, document, HTMLElement, getComputedStyle, requestAnimationFrame, URL, setTimeout */
// The browser half of `pnpm lesson check`: open the lesson in Chrome, watch for errors and page
// scroll, take the screenshots and check the answer. Functions given to `evaluate` run in the page.
import { join } from 'node:path';
import { judgeMinimum, num, oneLine, probePoints, searchLoss } from './pure.mjs';

export const VIEWS = [
  { name: 'laptop-light', width: 1280, height: 720, colorScheme: 'light', hasTouch: false },
  { name: 'laptop-dark', width: 1280, height: 720, colorScheme: 'dark', hasTouch: false },
  { name: 'tablet-light', width: 1024, height: 768, colorScheme: 'light', hasTouch: true },
  { name: 'tablet-dark', width: 1024, height: 768, colorScheme: 'dark', hasTouch: true },
];

const READY_MS = 20_000;
const ACTION_MS = 3000;
/** Playwright's errors carry a log after the first line. */
const brief = (e) => oneLine(e.message.split(/\nCall log/)[0], 200);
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

const settle = (page, ms = 500) =>
  page.evaluate(async (ms) => {
    await document.fonts.ready;
    await new Promise((done) => setTimeout(done, ms));
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
  }, ms);

/**
 * What is wrong with the page as it stands: nothing shown, a `Split` or `Stack` cell, kit part or
 * control with no size, page overflow (the lesson page hides its own, so nothing would scroll),
 * images that did not load, and text or controls that are outside the window or cut by a box that
 * hides its overflow. Parts that scroll inside themselves do not count.
 */
const inspect = (page) =>
  page.evaluate(async () => {
    const out = [];
    const lesson = document.querySelector('[data-testid="lesson"]');
    if (!lesson) return ['the lesson shows nothing'];
    const seen = (el) =>
      el.checkVisibility({ opacityProperty: true, visibilityProperty: true }) &&
      !el.closest('.katex-mathml');

    // What takes no room: nobody sees it, and a box that scrolls would hide that it is cut off.
    const PARTS = {
      '[data-testid="dial"]': 'Dial',
      '[data-testid="swap"]': 'Swap',
      '[data-testid="numberline"]': 'NumberLine',
      '[data-testid="model-canvas"]': 'ModelCanvas',
      '[data-testid="loss-curve-1d"]': 'LossCurve',
      '[data-testid="loss-readout"]': 'Loss',
      '[data-testid="example-strip"]': 'Examples',
      '[role="group"][aria-label="History"]': 'EditButtons',
    };
    const CELL = '[data-testid="lesson-cell"]';
    const SIZED = [CELL, ...Object.keys(PARTS), 'button, input, select, [role="slider"], canvas'];
    const partName = (el) => Object.entries(PARTS).find(([s]) => el.matches(s))?.[1];
    /** "cell 2 of the Split in cell 1 of the Stack": the cells around `el`, itself included. */
    const place = (el) => {
      const steps = [];
      for (let c = el.closest(CELL); c; c = c.parentElement.closest(CELL)) {
        const i = [...c.parentElement.children].indexOf(c) + 1;
        steps.push(`cell ${i} of the ${c.parentElement.dataset.kit}`);
      }
      return steps.join(' in ');
    };
    const empty = [];
    for (const el of lesson.querySelectorAll(SIZED.join(', '))) {
      // A cell with nothing in it (a part that returned null) is meant to take no room.
      if (!seen(el) || (el.matches(CELL) && el.childElementCount === 0)) continue;
      const r = el.getBoundingClientRect();
      if ((r.width >= 2 && r.height >= 2) || empty.some((e) => e.el.contains(el))) continue;
      const where = place(el);
      let name;
      if (el.matches(CELL)) {
        const held = Object.entries(PARTS)
          .filter(([s]) => el.querySelector(s))
          .map(([, n]) => n);
        name = held.length ? `${where} (holding ${held.join(', ')})` : where;
      } else {
        const what =
          partName(el) ?? `${el.getAttribute('role') ?? el.tagName.toLowerCase()} control`;
        name = `the ${what}${where && ` in ${where}`}`;
      }
      empty.push({ el, text: `${name} has no size` });
    }
    out.push(...empty.slice(0, 3).map((e) => e.text));
    if (empty.length > 3) out.push('more cells or controls have no size');

    // Text (per text node) and controls, with their boxes. KaTeX and svg count as one piece each.
    const WHOLE = '.katex, svg';
    const CONTROLS =
      'button, input, select, textarea, a[href], [role="slider"], canvas, img, video, svg, .katex';
    const items = [];
    const walker = document.createTreeWalker(lesson, 4 /* text */);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const el = n.parentElement;
      if (!n.textContent.trim() || el.closest(WHOLE) || !seen(el)) continue;
      const range = document.createRange();
      range.selectNodeContents(n);
      items.push({ el, name: `"${n.textContent.trim().slice(0, 40)}"`, box: range });
    }
    for (const el of lesson.querySelectorAll(CONTROLS)) {
      if (el.parentElement.closest(WHOLE) || !seen(el)) continue;
      const label = el.getAttribute('aria-label') ?? el.textContent.trim();
      const tag = el.classList.contains('katex') ? 'formula' : el.tagName.toLowerCase();
      items.push({ el, name: `${tag} "${(label ?? '').slice(0, 40)}"`, box: el });
    }

    /** Null: visually hidden on purpose. Else whether the box is cut, and by what. */
    const cut = (el, r) => {
      let [left, top, right, bottom] = [r.left, r.top, r.right, r.bottom];
      let skipStatic = false;
      let fixed = false;
      for (let a = el; a && a !== document.body; a = a.parentElement) {
        const css = getComputedStyle(a);
        const tiny = a.clientWidth <= 1 || a.clientHeight <= 1;
        if (css.clipPath !== 'none' || css.clip !== 'auto') return null;
        if (css.position === 'absolute' && css.overflow === 'hidden' && tiny) return null;
        const positioned = css.position !== 'static' || css.transform !== 'none';
        if (skipStatic && positioned) skipStatic = false;
        // The element's own hidden overflow: its content against its box. Images, canvases and
        // fields clip their content as a matter of course.
        if (
          a === el &&
          a instanceof HTMLElement &&
          !/^(IMG|CANVAS|VIDEO|INPUT|SELECT|TEXTAREA)$/.test(a.tagName)
        ) {
          const hides = (v) => v === 'hidden' || v === 'clip';
          if (
            (hides(css.overflowX) && a.scrollWidth - a.clientWidth > 3) ||
            (hides(css.overflowY) && a.scrollHeight - a.clientHeight > 3)
          ) {
            return 'by its own hidden overflow';
          }
        }
        // Not an absolute child of a box it is positioned outside.
        if (a !== el && !skipStatic && !fixed) {
          const b = a.getBoundingClientRect();
          const x0 = b.left + a.clientLeft;
          const y0 = b.top + a.clientTop;
          const x1 = x0 + a.clientWidth;
          const y1 = y0 + a.clientHeight;
          if (/auto|scroll/.test(css.overflowX)) {
            // What lies before the scroll origin cannot be scrolled to.
            if (left - x0 + a.scrollLeft < -3) return 'by the start of a scrolling box';
            [left, right] = [x0, x1];
          } else if (css.overflowX !== 'visible' && (left < x0 - 3 || right > x1 + 3)) {
            return 'by a box with overflow hidden';
          }
          if (/auto|scroll/.test(css.overflowY)) {
            if (top - y0 + a.scrollTop < -3) return 'by the start of a scrolling box';
            [top, bottom] = [y0, y1];
          } else if (css.overflowY !== 'visible' && (top < y0 - 3 || bottom > y1 + 3)) {
            return 'by a box with overflow hidden';
          }
        }
        if (css.position === 'absolute') skipStatic = true;
        if (css.position === 'fixed') fixed = true;
      }
      const { clientWidth: w, clientHeight: h } = document.documentElement;
      return left < -3 || top < -3 || right > w + 3 || bottom > h + 3 ? 'by the window' : false;
    };

    let shown = 0;
    const clipped = [];
    for (const { el, name, box } of items) {
      const r = box.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) continue;
      const by = cut(el, r);
      if (by === null) continue;
      shown++;
      if (by) clipped.push(`${name} is cut off ${by}`);
    }
    if (shown === 0) out.push('the lesson shows nothing (no text, control or graphic with a size)');
    out.push(...clipped.slice(0, 3));
    if (clipped.length > 3) out.push('more text or controls are cut off');

    for (const img of lesson.querySelectorAll('img')) {
      if (!img.complete || img.naturalWidth > 0) continue;
      // An SVG without a size of its own also has none, but it decodes.
      const ok = await img.decode().then(
        () => true,
        () => false,
      );
      if (!ok) out.push(`an image did not load: ${img.getAttribute('src') ?? '(no src)'}`);
    }

    const boxes = [document.documentElement, lesson];
    for (const [axis, size, client] of [
      ['horizontal', 'scrollWidth', 'clientWidth'],
      ['vertical', 'scrollHeight', 'clientHeight'],
    ]) {
      const worst = Math.max(...boxes.map((b) => b[size] - b[client]));
      if (worst > 1) out.push(`${axis} page overflow of ${worst}px`);
    }
    return out;
  });

const lessonMessage = (page) => page.locator('[data-testid="lesson-message"] p').allTextContents();

const kitProblems = (page) => page.locator('[data-testid="kit-problem"]').allTextContents();

// --- the answer ---

/** The slider that sets `param`: a Dial's, else a NumberLine's. */
const dialTrack = async (page, param) => {
  const of = (part, slider) =>
    page.locator(`[data-testid="${part}"][data-param="${param}"] [data-testid="${slider}"]`);
  const dial = of('dial', 'dial-track');
  return ((await dial.count()) ? dial : of('numberline', 'numberline-slider')).first();
};

const dialNow = async (track) => Number(await track.getAttribute('aria-valuenow'));

/** The range and step of a Dial or NumberLine, found by Home and then one arrow. Null: disabled. */
async function probeDial(page, param) {
  const track = await dialTrack(page, param);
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
  const kind = (await track.getAttribute('data-testid')) === 'dial-track' ? 'Dial' : 'NumberLine';
  return { param, kind, track, min, max, step, start };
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
    if (!losses) return NaN;
    // At a probability of exactly 0 or 1 the examples it got right come out as NaN (0 * log 0);
    // their loss is 0, as the kit shows it.
    let sum = 0;
    const cols = s.dataset.info.columns.length;
    const n = cols === 0 ? 1 : s.dataset.nTrain;
    const p =
      s.graph.predictions.length === 1
        ? s.predictPins(s.dataset.xTrain.slice(0, n * cols), n)?.[0]
        : undefined;
    losses.forEach((l, i) => {
      const q = p?.[p.length === 1 ? 0 : i];
      sum += Number.isNaN(l) && (q === 0 || q === 1) && s.dataset.yTrain[i] === q ? 0 : l;
    });
    return sum / losses.length;
  }, values);

async function checkParamAnswer(page, answer) {
  const { param, value, tol } = answer;
  const params = await modelParams(page);
  if (!(param in params)) {
    return {
      ok: false,
      reason: `answer.param "${param}" is not a Weight or Bias piece of the model`,
    };
  }
  if ((await (await dialTrack(page, param)).count()) === 0) {
    return {
      ok: null,
      reason: `the page has no Dial or NumberLine for "${param}", so the answer was not set as a student would`,
    };
  }
  const dial = await probeDial(page, param);
  if (!dial) {
    return { ok: false, reason: `the Dial or NumberLine for ${param} is hidden or disabled` };
  }
  if (value < dial.min - tol || value > dial.max + tol) {
    return {
      ok: false,
      reason: `the ${dial.kind} for ${param} goes from ${num(dial.min)} to ${num(dial.max)} and cannot reach ${num(value)}`,
    };
  }
  const reached = await driveDial(dial, value);
  if (Math.abs(reached - value) > tol + 1e-9) {
    return {
      ok: false,
      reason: `the ${dial.kind} for ${param} cannot be set within ${num(tol)} of ${num(value)} (nearest ${num(reached)})`,
    };
  }
  const stored = (await modelParams(page))[param];
  if (Math.abs(stored - reached) > Math.max(1e-6, dial.step / 2)) {
    return {
      ok: false,
      reason: `the ${dial.kind} shows ${num(reached)} but ${param} is ${num(stored)}`,
    };
  }
  const points = probePoints(answer, dial);
  const point = async (x) => ({ x, loss: await lossAt(page, { [param]: x }) });
  const beside = [];
  for (const x of points.beside) beside.push(await point(x));
  const judged = judgeMinimum(answer, await point(points.at), beside);
  const how = `${param} set to ${num(reached)} with the ${dial.kind}'s keyboard`;
  return { ok: judged.ok, reason: judged.ok ? `${how}; ${judged.reason}` : judged.reason };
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
      reason: 'a loss answer needs a Dial or NumberLine on the page to reach it, and there is none',
    };
  }
  await lossAt(page, Object.fromEntries(dials.map((d) => [d.param, d.start])));
  const found = await searchLoss((v) => lossAt(page, v), dials, loss, tol, {
    onlyParam: Object.keys(params).length === 1,
  });
  for (const dial of dials) await driveDial(dial, found.values[dial.param]);
  const shown = await lossAt(page, {});
  const where = (values) => dials.map((d) => `${d.param}=${num(values[d.param])}`).join(', ');
  const at = where(found.values);
  if (shown === loss || Math.abs(shown - loss) <= tol) {
    const { lowest } = found;
    const smaller =
      lowest.loss < loss - tol
        ? `; a smaller loss exists, ${num(lowest.loss)} at ${where(lowest.values)}`
        : '';
    return {
      ok: true,
      reason: `loss ${num(shown)} (declared ${num(loss)}) is reachable, at ${at} with the Dials' keyboard (not checked to be the smallest)${smaller}`,
    };
  }
  const closest = `closest ${num(shown)} at ${at}`;
  return found.proven
    ? {
        ok: false,
        reason: `no value of the Dial gives a loss within ${num(tol)} of ${num(loss)} (${closest})`,
      }
    : {
        ok: null,
        reason: `a loss within ${num(tol)} of ${num(loss)} was not found (${closest}); the search does not try every setting`,
      };
}

/** Every Dial and NumberLine on the page to both ends and back, to see what only a move shows. */
async function moveDials(page) {
  const ids = await page
    .locator('[data-testid="dial"], [data-testid="numberline"]')
    .evaluateAll((els) => [...new Set(els.map((e) => e.dataset.param))]);
  for (const id of ids) {
    const dial = await probeDial(page, id);
    if (!dial) continue;
    for (const key of ['End', 'Home']) {
      // The lesson may have stopped on the way.
      if ((await lessonMessage(page)).length) return;
      await dial.track.focus();
      await dial.track.press(key);
      await dial.track.blur();
      await settle(page, 100);
    }
    if ((await lessonMessage(page)).length) return;
    await driveDial(dial, dial.start);
  }
}

/**
 * Every option of every Swap on the page in turn, `look`ing after each, then back to what was
 * chosen as the lesson opened (by undo when nothing was).
 */
async function tryOptions(page, look) {
  const swaps = page.locator('[data-testid="swap"]');
  for (let i = 0; i < (await swaps.count()); i++) {
    // `look` reports a cell or Swap with no size; its radios cannot be clicked.
    const hidden = await swaps.nth(i).evaluate((el) => {
      for (let a = el; a; a = a.parentElement) {
        if (a !== el && !a.matches('[data-testid="lesson-cell"]')) continue;
        const r = a.getBoundingClientRect();
        if (r.width < 2 || r.height < 2) return true;
      }
      return false;
    });
    if (hidden) continue;
    const radios = swaps.nth(i).locator('input[type="radio"]');
    const n = await radios.count();
    const first = await radios.evaluateAll((els) => els.findIndex((e) => e.checked));
    const steps = () => page.evaluate(() => window.__tinker.store.getState().past.length);
    const before = await steps();
    for (let k = 0; k < n; k++) {
      if ((await lessonMessage(page)).length) return;
      // A choice that crashes the page takes the radio with it: `look` says what happened.
      await radios
        .nth(k)
        .check()
        .catch(async (e) => {
          if ((await lessonMessage(page)).length === 0) throw e;
        });
      await settle(page, 100);
      await look(` after choosing option ${k + 1} of a Swap`);
    }
    if ((await lessonMessage(page)).length) return;
    if (first >= 0) await radios.nth(first).check();
    else {
      for (let extra = (await steps()) - before; extra > 0; extra--) {
        await page.evaluate(() => window.__tinker.store.getState().undo());
      }
    }
    await settle(page, 100);
  }
}

// --- one view ---

/** Requests for these must not be answered with a page: Vite does so for a file that is missing. */
const FILES = ['image', 'font', 'media', 'script', 'stylesheet', 'fetch', 'xhr'];

/**
 * Opens the lesson in one viewport and theme. `problem(text)` is called for everything wrong.
 * With `interact`, the Dials and Swaps are moved after the screenshot and then the answer is checked. The
 * context stays open (in `contexts`), so that later errors are still heard.
 */
async function checkView(browser, view, { url, dir, answer, interact, problem, stage, contexts }) {
  const context = await openContext(browser, view);
  contexts.push(context);
  const result = { shot: null, answer: null, loaded: false };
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
    const path = () => oneLine(new URL(r.url()).pathname, 150);
    if (r.status() >= 400) problem(`request failed: HTTP ${r.status()} ${path()}`);
    else if (
      local(r.url()) &&
      FILES.includes(r.request().resourceType()) &&
      r.headers()['content-type']?.includes('text/html')
    ) {
      problem(`missing file: ${path()} (the server answered with the app's page)`);
    }
  });

  // What was already reported for this view is not repeated after the Dials or the answer.
  const reported = new Set();
  const look = async (after = '') => {
    const found = [
      ...(await lessonMessage(page)).map((t) => `the page shows "${oneLine(t)}"`),
      ...(await kitProblems(page)).map((t) => `the page shows "${oneLine(t)}"`),
      ...(await inspect(page)).map((t) => oneLine(t)),
    ];
    for (const text of found) {
      if (!reported.has(text)) problem(`${text}${after}`);
      reported.add(text);
    }
  };

  /** A control that failed because the lesson stopped under it: `look` reports the crash. */
  const failedControl = async (text) => {
    if ((await lessonMessage(page)).length === 0) problem(text);
  };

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
  if (message) {
    problem(`the page shows "${oneLine(message)}"`);
    reported.add(`the page shows "${oneLine(message)}"`);
  } else {
    result.loaded = true;
    await look();
  }
  result.shot = join(dir, `${view.name}.png`);
  await page.screenshot({ path: result.shot });

  // A Dial that went away must not hold the run up.
  page.setDefaultTimeout(ACTION_MS);
  if (interact && result.loaded) {
    stage('moving the Dials');
    try {
      await moveDials(page);
    } catch (e) {
      await failedControl(`the Dials could not be moved: ${brief(e)}`);
    }
    await settle(page);
    await look(' after moving the Dials');
    stage('trying the Swaps');
    try {
      await tryOptions(page, look);
    } catch (e) {
      await failedControl(`a Swap could not be tried: ${brief(e)}`);
    }
    await look(' after trying the Swaps');
  }
  const [stopped] = answer && result.loaded ? await lessonMessage(page) : [];
  if (stopped) {
    result.answer = {
      ok: null,
      reason: `the lesson stopped while the controls were being moved ("${oneLine(stopped)}")`,
    };
  } else if (answer && result.loaded) {
    stage('checking the answer');
    try {
      result.answer = await ('param' in answer ? checkParamAnswer : checkLossAnswer)(page, answer);
    } catch (e) {
      const [crash] = await lessonMessage(page);
      result.answer = crash
        ? { ok: null, reason: `the lesson stopped ("${oneLine(crash)}")` }
        : { ok: false, reason: `the check stopped: ${brief(e)}` };
    }
    await settle(page);
    await look(' after setting the answer');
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
  const contexts = [];
  const results = await Promise.all(
    VIEWS.map((view, i) =>
      checkView(browser, view, {
        url,
        dir,
        answer: i === 0 ? answer : undefined,
        interact: i === 0,
        contexts,
        problem: problemIn(view.name),
        stage,
      }).catch((e) => {
        problemIn(view.name)(`the check stopped: ${oneLine(e.message, 200)}`);
        return {
          shot: null,
          answer: answer && { ok: null, reason: 'the check of the page stopped (see above)' },
          loaded: false,
        };
      }),
    ),
  );
  // Every view was listened to until here, the end of the longest one.
  await Promise.all(contexts.map((c) => c.close().catch(() => {})));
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
