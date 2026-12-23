import { beforeEach, describe, expect, it } from 'vitest';
import { applyMoves, createSolvedCube, toKociembaFaceletString } from '../core/cubeEngine';
import {
  clearPersistedState,
  loadPersistedState,
  PersistedCubeData,
  savePersistedState,
  STORAGE_KEY,
} from './persistence';

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear: () => store.clear(),
    getItem: (key: string) => store.get(key) ?? null,
    key: (index: number) => Array.from(store.keys())[index] ?? null,
    removeItem: (key: string) => {
      store.delete(key);
    },
    setItem: (key: string, value: string) => {
      store.set(key, value);
    },
  };
}

describe('persistence (localStorage state saving)', () => {
  let storage: Storage;

  beforeEach(() => {
    storage = createMemoryStorage();
  });

  it('saves and restores cubeState, history, redoStack, moveCount, and preferences faithfully', () => {
    const scrambled = applyMoves(createSolvedCube(), ['R', 'U', "F'", 'L2']);
    const data: PersistedCubeData = {
      version: 1,
      cubeState: scrambled,
      history: ['R', 'U', "F'", 'L2'],
      redoStack: ['D'],
      moveCount: 4,
      selectedSolverId: 'beginner-lbl',
      soundEnabled: false,
      animationSpeed: 1.5,
      solverPanelCollapsed: true,
      keymapMode: 'ergonomic',
      scrambleDepth: 4,
    };

    savePersistedState(data, storage);
    const loaded = loadPersistedState(storage);

    expect(loaded).not.toBeNull();
    expect(toKociembaFaceletString(loaded!.cubeState)).toBe(toKociembaFaceletString(scrambled));
    expect(loaded!.history).toEqual(['R', 'U', "F'", 'L2']);
    expect(loaded!.redoStack).toEqual(['D']);
    expect(loaded!.moveCount).toBe(4);
    expect(loaded!.selectedSolverId).toBe('beginner-lbl');
    expect(loaded!.soundEnabled).toBe(false);
    expect(loaded!.animationSpeed).toBe(1.5);
    expect(loaded!.solverPanelCollapsed).toBe(true);
    expect(loaded!.keymapMode).toBe('ergonomic');
    expect(loaded!.scrambleDepth).toBe(4);
  });

  it('returns null safely when storage is empty or contains corrupted JSON', () => {
    expect(loadPersistedState(storage)).toBeNull();

    storage.setItem(STORAGE_KEY, '{not valid json');
    expect(loadPersistedState(storage)).toBeNull();
  });

  it('returns null safely when stored cube state is malformed or wrong version', () => {
    storage.setItem(
      STORAGE_KEY,
      JSON.stringify({ version: 999, cubeState: { cubies: [] } })
    );
    expect(loadPersistedState(storage)).toBeNull();

    storage.setItem(
      STORAGE_KEY,
      JSON.stringify({ version: 1, cubeState: { cubies: [{ id: 'broken' }] } })
    );
    expect(loadPersistedState(storage)).toBeNull();
  });

  it('clears persisted state cleanly', () => {
    savePersistedState(
      {
        version: 1,
        cubeState: createSolvedCube(),
        history: [],
        redoStack: [],
        moveCount: 0,
        selectedSolverId: 'kociemba',
        soundEnabled: true,
        animationSpeed: 1,
        solverPanelCollapsed: false,
        keymapMode: 'beginner',
      },
      storage
    );
    clearPersistedState(storage);
    expect(loadPersistedState(storage)).toBeNull();
  });
});
