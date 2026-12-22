import { useEffect } from 'react';
import { deleteEdge, deleteNode, parsePort, removePrediction } from '@tinker/core';
import { canvasDraws, pinRolesNow, uiShown } from '../state/disclosure.js';
import { lockedIds } from '../state/locks.js';
import { selectionDrawnOn } from '../state/selectionTab.js';
import { useStore } from '../state/store.js';
import { analyseWithTrees } from '../state/treeFits.js';
import { edgeIndexOf } from './pure.js';

/** Delete the selected piece or wire through the undo history; a refused edit shows its toast. */
export function deleteSelection(): void {
  const state = useStore.getState();
  const { graph, selection, apply, select, dataset } = state;
  if (!selection) return;
  // Only what the canvas on screen draws can be deleted (the Code tab draws none).
  const { tab, ui } = canvasDraws(state);
  if (!selectionDrawnOn(selection, graph, analyseWithTrees(graph, dataset), tab, ui)) {
    return;
  }
  if (selection.kind === 'node') {
    if (apply(deleteNode(graph, selection.id, { locked: lockedIds() })).ok) select(null);
    return;
  }
  if (selection.kind === 'pin') {
    // A ŷ pin is removed; the L pin only moves (there is always one L pin to place).
    // A pin of a role the tab cannot set (ŷ on the loss tab) is left alone too.
    if (selection.role !== 'pred' || !pinRolesNow().includes('pred')) return;
    const i = graph.predictions.findIndex((x) => parsePort(x).node === selection.node);
    if (i >= 0 && apply(removePrediction(graph, i, { locked: lockedIds() })).ok) select(null);
    return;
  }
  if (selection.kind !== 'wire') return; // an edge or unit is not deleted (ran.2 removes units)
  const i = edgeIndexOf(graph, selection.from, selection.to);
  if (i < 0) return;
  if (apply(deleteEdge(graph, i, { locked: lockedIds() })).ok) select(null);
}

/**
 * Whether keyboard shortcuts should leave this event target to the browser (typing in a field).
 * A radio button holds no text: undo must work right after choosing one.
 */
function isEditable(t: EventTarget | null): boolean {
  if (!(t instanceof HTMLElement)) return false;
  if (t instanceof HTMLInputElement && t.type === 'radio') return false;
  return t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName);
}

/** A slider or radio button: a key pressed there is meant for it, not for the selected piece. */
function isControl(t: EventTarget | null): boolean {
  return t instanceof Element && t.matches('[role="slider"], input[type="radio"]');
}

let users = 0;

/**
 * Delete or Backspace delete the selection (not from a slider or radio button); Ctrl/Cmd+Z undoes, with Shift (or Ctrl+Y) redoes.
 * One listener however many callers (a lesson page and a canvas inside it).
 */
export function useEditShortcuts(): void {
  useEffect(() => {
    users += 1;
    if (users === 1) window.addEventListener('keydown', onKey);
    return () => {
      users -= 1;
      if (users === 0) window.removeEventListener('keydown', onKey);
    };
  }, []);
}

const onKey = (e: KeyboardEvent): void => {
  if (isEditable(e.target)) return;
  const s = useStore.getState();
  const mod = e.ctrlKey || e.metaKey;
  // A hidden undo or redo control disables its shortcut too (preset disclosure).
  if (mod && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    if (e.shiftKey) {
      if (uiShown('btn-redo')) s.redo();
    } else if (uiShown('btn-undo')) s.undo();
  } else if (mod && e.key.toLowerCase() === 'y') {
    e.preventDefault();
    if (uiShown('btn-redo')) s.redo();
  } else if (!mod && (e.key === 'Delete' || e.key === 'Backspace')) {
    if (!s.selection || isControl(e.target)) return;
    e.preventDefault();
    deleteSelection();
  }
};
