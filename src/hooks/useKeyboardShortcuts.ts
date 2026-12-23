import { useEffect } from 'react';
import { useCubeStore } from '../store/useCubeStore';
import { resolveKeyAction } from './keymap';

export function useKeyboardShortcuts() {
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }

      const store = useCubeStore.getState();

      // Help overlay
      if (e.key === '?' || (e.key === '/' && e.shiftKey)) {
        e.preventDefault();
        store.setShowShortcutsModal(!store.showShortcutsModal);
        return;
      }
      if (e.key === 'Escape' && store.showShortcutsModal) {
        e.preventDefault();
        store.setShowShortcutsModal(false);
        return;
      }

      // Undo / Redo
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) store.redo();
        else store.undo();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        store.redo();
        return;
      }

      // Ignore other modifier combos (e.g. Cmd+R page refresh)
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      const action = resolveKeyAction({ key: e.key, shiftKey: e.shiftKey }, store.keymapMode);
      if (!action) return;

      switch (action.type) {
        case 'view-move':
          e.preventDefault();
          store.enqueueViewRelativeMove(action.move);
          break;
        case 'camera-nudge':
          e.preventDefault();
          store.nudgeCamera(action.yawDeg, action.pitchDeg, action.rollDeg);
          break;
        case 'camera-flip':
          e.preventDefault();
          store.flipCameraUpsideDown();
          break;
        case 'camera-preset':
          e.preventDefault();
          store.selectCameraPreset(action.preset);
          break;
        case 'camera-focus-move':
          if (store.solution || store.hint) {
            e.preventDefault();
            store.focusActiveGuidedMove();
          }
          break;
        case 'hint':
          e.preventDefault();
          if (!store.hint) {
            void store.requestHint();
          } else if (!store.hint.moveRevealed) {
            store.revealHintMove();
          } else {
            store.executeHintMove();
          }
          break;
        case 'solver-toggle-play':
          if (store.solution) {
            e.preventDefault();
            store.toggleAutoPlay();
          }
          break;
        case 'solver-step-back':
          if (store.solution) {
            e.preventDefault();
            store.stepBackward();
          }
          break;
        case 'solver-step-forward':
          if (store.solution) {
            e.preventDefault();
            store.stepForward();
          }
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);
}
