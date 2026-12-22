/* global process, console, URL, setTimeout */
// `pnpm lesson check <slug>` and `pnpm lesson list` (CONTRACTS.md section 13). Opt-in, never part
// of `pnpm test`; needs an installed Chrome (CHROME_PATH overrides where to look). Every failure is
// one `FAIL` line with the reason and where. Exit codes: 0 pass, 1 fail, 2 not checked (no Chrome).
import { spawn } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { mkdir, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';
import { chromium } from 'playwright-core';
import { checkInBrowser } from './browser.mjs';
import { oneLine, parseArgs } from './pure.mjs';

const root = fileURLToPath(new URL('../..', import.meta.url));
const web = join(root, 'packages/web');
const lessons = join(web, 'src/lessons');
const TIMEOUT_S = Number(process.env.LESSON_CHECK_TIMEOUT) || 90;
const started = Date.now();

const children = new Set();
let server = null;
let browser = null;
let stage = 'starting';

let ending = false;
/** Nothing is printed after the run is cut short: what follows would only be fallout. */
const say = (text) => {
  if (!ending) console.log(text);
};
const line = (status, what, text) => say(`${status.padEnd(4)} ${what}: ${text}`);
/** Vite's and Chrome's errors carry code frames and logs after the first line. */
const brief = (e) => oneLine(String(e?.message ?? e).split(/╭|\nBrowser logs|\nCall log/)[0], 250);

async function cleanup() {
  for (const child of children) child.kill('SIGKILL');
  const closing = Promise.allSettled([browser?.close(), server?.close()]);
  // Never wait long: exiting also kills a Chrome that playwright launched.
  await Promise.race([closing, new Promise((done) => setTimeout(done, 4000).unref())]);
}

async function end(code) {
  if (ending) return;
  ending = true;
  await cleanup();
  process.exit(code);
}

function guard() {
  for (const [signal, code] of [
    ['SIGINT', 130],
    ['SIGTERM', 143],
    ['SIGHUP', 129],
  ]) {
    process.on(signal, () => {
      say(`FAIL interrupted: ${signal} while ${stage}`);
      void end(code);
    });
  }
  const crash = (e) => {
    say(`FAIL lesson tool: ${brief(e)} (while ${stage})`);
    void end(1);
  };
  process.on('uncaughtException', crash);
  process.on('unhandledRejection', crash);
  setTimeout(() => {
    say(
      `FAIL timeout: not finished after ${TIMEOUT_S} s, in the step "${stage}"; a busy machine or a hanging lesson can cause this, and LESSON_CHECK_TIMEOUT (seconds) raises the limit`,
    );
    void end(1);
  }, TIMEOUT_S * 1000).unref();
}

/** A lesson that loops for ever in Node blocks every timer here, so a second thread watches. */
function watchdog() {
  const worker = new Worker(
    `const { writeSync } = require('node:fs');
     const { workerData: ms } = require('node:worker_threads');
     setTimeout(() => {
       writeSync(1, 'FAIL timeout: not finished in the step "loading the lesson in Node"; a busy machine or a hanging lesson can cause this, and LESSON_CHECK_TIMEOUT (seconds) raises the limit\\n');
       process.kill(process.pid, 'SIGKILL');
     }, ms);`,
    { eval: true, workerData: TIMEOUT_S * 1000 },
  );
  worker.unref();
  return () => worker.terminate();
}

/** Runs a Node program from the repo root and collects its output. */
function run(args) {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, args, { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
    children.add(child);
    let out = '';
    let err = '';
    child.stdout.on('data', (d) => (out += d));
    child.stderr.on('data', (d) => (err += d));
    child.on('close', (code) => {
      children.delete(child);
      resolve({ code, out, err });
    });
  });
}

const firstLines = (list, what) => {
  for (const text of list.slice(0, 5)) line('FAIL', what, text);
  if (list.length > 5) line('FAIL', what, `and ${list.length - 5} more`);
};

async function typecheck(slug) {
  const r = await run([
    'node_modules/typescript/bin/tsc',
    '-b',
    'packages/web',
    '--pretty',
    'false',
  ]);
  if (r.code === 0) return { ok: true, lines: ['tsc -b packages/web'] };
  const errors = `${r.out}\n${r.err}`.split('\n').filter((l) => /error TS\d+/.test(l));
  const own = `src/lessons/${slug}/`;
  errors.sort((a, b) => Number(b.includes(own)) - Number(a.includes(own)));
  const lines = errors.map((e) => oneLine(e) + (e.includes(own) ? '' : ' (outside this lesson)'));
  return { ok: false, lines: lines.length ? lines : [oneLine(r.err || r.out)] };
}

async function lint(folder) {
  const rel = relative(root, folder);
  const [es, pretty] = await Promise.all([
    // --no-inline-config: an `eslint-disable` comment must not hide a forbidden import.
    run(['node_modules/eslint/bin/eslint.js', '--no-inline-config', '--format', 'json', rel]),
    run(['node_modules/prettier/bin/prettier.cjs', '--list-different', rel]),
  ]);
  const lines = [];
  if (es.code !== 0) {
    let files = [];
    try {
      files = JSON.parse(es.out);
    } catch {
      lines.push(oneLine(`eslint: ${es.err || es.out}`));
    }
    for (const f of files) {
      for (const m of f.messages) {
        if (m.severity < 2) continue;
        lines.push(
          oneLine(`${relative(root, f.filePath)}:${m.line}: ${m.message} (${m.ruleId ?? 'parse'})`),
        );
      }
    }
  }
  if (pretty.code === 1) {
    for (const f of pretty.out.trim().split('\n')) {
      lines.push(`${f}: not formatted (run pnpm exec prettier --write ${f})`);
    }
  } else if (pretty.code !== 0)
    lines.push(oneLine(`prettier: ${pretty.err.trim().split('\n')[0]}`));
  return { ok: lines.length === 0, lines };
}

async function startServer({ listen }) {
  const require = createRequire(join(web, 'package.json'));
  const vite = await import(pathToFileURL(require.resolve('vite')).href);
  server = await vite.createServer({
    root: web,
    configFile: join(web, 'vite.config.ts'),
    // Its own cache, so a running `pnpm dev` is not disturbed.
    cacheDir: join(web, 'node_modules/.vite-lesson'),
    logLevel: 'silent',
    clearScreen: false,
    server: listen
      ? { host: '127.0.0.1', port: 0, strictPort: false, hmr: false, watch: null }
      : { middlewareMode: true, hmr: false, watch: null, ws: false },
  });
  if (!listen) return null;
  await server.listen();
  return `http://127.0.0.1:${server.httpServer.address().port}`;
}

const slugs = () =>
  readdirSync(lessons, { withFileTypes: true })
    .filter((d) => d.isDirectory() && d.name !== 'kit')
    .filter((d) => existsSync(join(lessons, d.name, 'index.tsx')))
    .map((d) => d.name)
    .sort();

/** The lesson's definition, imported in Node through Vite. */
const loadLesson = async (slug) =>
  (await server.ssrLoadModule(`/src/lessons/${slug}/index.tsx`)).default;

async function list() {
  guard();
  await startServer({ listen: false });
  let code = 0;
  for (const slug of slugs()) {
    try {
      const { title } = await loadLesson(slug);
      console.log(`${slug}  ${title}${slug.startsWith('_') ? '  (development only)' : ''}`);
    } catch (e) {
      line('FAIL', slug, `cannot be loaded: ${brief(e)}`);
      code = 1;
    }
  }
  await end(code);
}

/** The model as the page will read it: `parseFile`, the answer's parameter included. */
async function checkModel(slug, lesson) {
  const where = `packages/web/src/lessons/${slug}`;
  if (lesson?.slug !== slug) {
    return {
      ok: false,
      reason: `the slug is "${lesson?.slug}" but the folder is "${slug}" (${where}/index.tsx)`,
    };
  }
  const { parseFile } = await server.ssrLoadModule(join(root, 'packages/core/src/index.ts'));
  const parsed = parseFile(lesson.model);
  if (!parsed.ok) return { ok: false, reason: `${oneLine(parsed.error)} (the model of ${where})` };
  return { ok: true };
}

const chromePath = () =>
  process.env.CHROME_PATH ??
  [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  ].find((p) => existsSync(p));

async function check(slug) {
  const known = slugs();
  if (!known.includes(slug)) {
    line('FAIL', 'lesson', `there is no lesson "${oneLine(slug, 60)}"; known: ${known.join(', ')}`);
    process.exit(1);
  }
  const folder = join(lessons, slug);
  const dir = join(root, 'lesson-shots', slug);
  const unchecked = [];
  let failed = false;
  const fail = (what, text) => {
    failed = true;
    line('FAIL', what, text);
  };
  const skip = (what, why) => {
    unchecked.push(what);
    line('SKIP', what, `not checked: ${why}`);
  };
  // No screenshot of an earlier run may look like one of this run.
  await rm(dir, { recursive: true, force: true });

  stage = 'typechecking and linting';
  const statics = Promise.all([typecheck(slug), lint(folder)]);
  const url = await startServer({ listen: true });
  // Both are done before any lesson code runs in Node: a tool killed there leaves no child.
  const [types, style] = await statics;
  let lesson = null;
  let modelOk = false;
  const stopWatchdog = watchdog();
  try {
    stage = 'loading the lesson in Node';
    lesson = await loadLesson(slug);
    const model = await checkModel(slug, lesson);
    modelOk = model.ok;
    if (model.ok) line('ok', 'model', 'parseFile accepts it');
    else fail('model', model.reason);
  } catch (e) {
    fail('load', `packages/web/src/lessons/${slug}/index.tsx: ${brief(e)}`);
  }
  stopWatchdog();
  // From here on the event loop is free (only the browser runs lesson code), so signals and the
  // timer can clean up.
  guard();

  if (types.ok) line('ok', 'typecheck', types.lines[0]);
  else {
    failed = true;
    firstLines(types.lines, 'typecheck');
  }
  if (style.ok) line('ok', 'lint', `eslint and prettier on ${relative(root, folder)}`);
  else {
    failed = true;
    firstLines(style.lines, 'lint');
  }

  let shots = [];
  let chromeMissing = false;
  const what = ['page', 'answer', 'screenshots'];
  if (!modelOk) {
    for (const w of what) skip(w, 'the lesson or its model did not load');
  } else {
    const executablePath = chromePath();
    stage = 'starting Chrome';
    try {
      if (!executablePath || !existsSync(executablePath)) {
        throw new Error(`no Chrome at ${executablePath ?? 'the usual places'}`);
      }
      browser = await chromium.launch({
        executablePath,
        headless: true,
        handleSIGINT: false,
        handleSIGTERM: false,
        handleSIGHUP: false,
      });
    } catch (e) {
      chromeMissing = true;
      for (const w of what) skip(w, `Chrome could not be started (${brief(e)}); set CHROME_PATH`);
    }
    if (browser) {
      await mkdir(dir, { recursive: true });
      const result = await checkInBrowser(browser, {
        url: `${url}/#/lesson/${slug}`,
        dir,
        answer: lesson.answer,
        stage: (s) => (stage = s),
      });
      shots = result.shots;
      for (const p of result.problems) fail('page', `${p.text} [lesson ${slug}: ${p.where}]`);
      if (result.problems.length === 0) {
        line(
          'ok',
          'page',
          'no errors, error message, missing file, page overflow or cut-off text found (laptop 1280x720 and touch tablet 1024x768, light and dark)',
        );
      }
      say(
        'note clipping: only text and controls cut off by the window or a hidden overflow are detected; look at the screenshots for other clipping and overlap',
      );
      if (!lesson.answer) skip('answer', 'the lesson declares no answer');
      else if (!result.answer) skip('answer', 'the page did not become ready');
      else if (result.answer.ok === null) skip('answer', result.answer.reason);
      else if (result.answer.ok) line('ok', 'answer', result.answer.reason);
      else fail('answer', `${result.answer.reason} [lesson ${slug}]`);
    }
  }

  if (shots.length) {
    say(`screenshots (as the page opens${failed ? '; taken despite the failures' : ''}):`);
    for (const path of shots) say(`  ${path}`);
  }
  const seconds = ((Date.now() - started) / 1000).toFixed(1);
  const rest = unchecked.length ? `, NOT checked: ${[...new Set(unchecked)].join(', ')}` : '';
  say(`${failed ? 'FAIL' : chromeMissing ? 'NOT CHECKED' : 'PASS'} ${slug} (${seconds} s${rest})`);
  await end(failed ? 1 : chromeMissing ? 2 : 0);
}

const args = parseArgs(process.argv.slice(2));
if (args.error) {
  console.log(args.error);
  process.exit(1);
}
try {
  await (args.command === 'list' ? list() : check(args.slug));
} catch (e) {
  console.log(`FAIL lesson tool: ${brief(e)} (while ${stage})`);
  await end(1);
}
