// @vitest-environment jsdom
// tinker-3c8: startRouting with the real store and real hash changes (lectureRoute.test.ts covers
// only the pure routeStep).
import { afterAll, afterEach, beforeAll, expect, test, vi } from 'vitest';
import { presetTitle } from '../src/presets/index.js';
import { startRouting } from '../src/routes/useRoute.js';
import { useStore } from '../src/state/store.js';
import { loadBundled } from '../src/topbar/PresetMenu.js';
import { mlpGraph } from './mlpGraph.js';

/** Presets whose load is held back until released, as one on a real dataset would be. */
const held = vi.hoisted(() => new Map<string, Promise<void>>());
vi.mock('../src/topbar/PresetMenu.js', async (original) => {
  const real = await original<typeof import('../src/topbar/PresetMenu.js')>();
  return {
    ...real,
    loadBundled: (name: string) => {
      const wait = held.get(name);
      if (!wait) return real.loadBundled(name);
      void wait.then(() => real.loadBundled(name));
      return true;
    },
  };
});

const s = () => useStore.getState();
const title = (k: number) => presetTitle(`lecture1-stage${k}`);
const stageHash = (k: number) => `#/lecture1/stage${k}`;
const settle = () => new Promise((r) => setTimeout(r, 50));
const changed = () => new Promise((r) => window.addEventListener('hashchange', r, { once: true }));

/** A link click: the browser changes the hash and delivers hashchange later. */
async function go(hash: string): Promise<void> {
  const done = changed();
  window.location.hash = hash;
  await done;
}
async function move(by: -1 | 1): Promise<void> {
  const done = changed();
  window.history.go(by);
  await done;
}
async function shows(k: number): Promise<void> {
  await vi.waitFor(() => expect(s().preset?.title).toBe(title(k)));
  await settle();
  expect(s().preset?.title).toBe(title(k));
  expect(window.location.hash).toBe(stageHash(k));
}

let stop: () => void;
beforeAll(() => {
  s().loadGraph(mlpGraph());
  stop = startRouting();
});
afterAll(() => stop());
afterEach(async () => {
  held.clear();
  await go('#/');
});

test('Next and Previous load the stage and keep the URL', async () => {
  for (const k of [0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0]) {
    const past = s().past.length;
    await go(stageHash(k));
    await shows(k);
    expect(s().past.length).toBe(past + 1);
  }
});

test('a store update before hashchange is delivered keeps the new hash', async () => {
  await go(stageHash(1));
  await shows(1);
  const done = changed();
  window.location.hash = stageHash(2);
  useStore.setState({ step: s().step + 1 }); // a training frame
  expect(window.location.hash).toBe(stageHash(2));
  await done;
  await shows(2);
});

test('back and forward move between stages', async () => {
  await go(stageHash(1));
  await go(stageHash(2));
  await shows(2);
  await move(-1);
  await shows(1);
  await move(1);
  await shows(2);
});

test('a stage that loads late keeps the URL, then arms', async () => {
  await go(stageHash(1));
  await shows(1);
  let release = () => {};
  held.set('lecture1-stage2', new Promise<void>((r) => (release = r)));
  await go(stageHash(2));
  useStore.setState({ step: s().step + 1 });
  expect(window.location.hash).toBe(stageHash(2));
  expect(s().preset?.title).toBe(title(1));
  release();
  await shows(2);
  loadBundled('linear');
  expect(window.location.hash).toBe('');
});

test('another preset, or Undo past the load, clears the hash without a history entry', async () => {
  await go(stageHash(1));
  await shows(1);
  await go(stageHash(2));
  await shows(2);
  const length = window.history.length;
  s().undo(); // back to stage 1's model
  expect(window.location.hash).toBe('');
  expect(s().preset?.title).toBe(title(1));
  await go(stageHash(3));
  await shows(3);
  loadBundled('linear');
  expect(window.location.hash).toBe('');
  expect(window.history.length).toBe(length + 1);
});
