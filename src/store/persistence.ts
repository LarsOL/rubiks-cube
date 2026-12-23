import { parseMove } from '../core/cubeEngine';
import { CubeSkinId, CubeState, KeymapMode, MoveNotation, StickerColor } from '../core/types';

export const STORAGE_KEY = 'cubex:state:v1';

export interface PersistedCubeData {
  version: 1;
  cubeState: CubeState;
  history: MoveNotation[];
  redoStack: MoveNotation[];
  moveCount: number;
  selectedSolverId: string;
  soundEnabled: boolean;
  animationSpeed: number;
  solverPanelCollapsed: boolean;
  keymapMode: KeymapMode;
  cubeSkin?: CubeSkinId;
  colorblindMode?: boolean;
  showNetMap?: boolean;
  scrambleDepth?: number;
}

const VALID_COLORS = new Set<StickerColor>(['W', 'Y', 'R', 'O', 'G', 'B']);
const VALID_FACES = new Set(['U', 'D', 'R', 'L', 'F', 'B']);

function getDefaultStorage(): Storage | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage;
    }
  } catch {
    return null;
  }
  return null;
}

function isValidCubeState(candidate: unknown): candidate is CubeState {
  if (!candidate || typeof candidate !== 'object') return false;
  const cubies = (candidate as { cubies?: unknown }).cubies;
  if (!Array.isArray(cubies) || cubies.length !== 27) return false;

  let stickerCount = 0;
  for (const c of cubies) {
    if (!c || typeof c !== 'object') return false;
    const { id, position, stickers } = c as Record<string, unknown>;
    if (typeof id !== 'string') return false;
    if (
      !Array.isArray(position) ||
      position.length !== 3 ||
      !position.every((n) => n === -1 || n === 0 || n === 1)
    ) {
      return false;
    }
    if (!stickers || typeof stickers !== 'object') return false;
    for (const [face, color] of Object.entries(stickers as Record<string, unknown>)) {
      if (!VALID_FACES.has(face) || !VALID_COLORS.has(color as StickerColor)) {
        return false;
      }
      stickerCount++;
    }
  }
  return stickerCount === 54;
}

function isValidMoveArray(arr: unknown): arr is MoveNotation[] {
  if (!Array.isArray(arr)) return false;
  try {
    for (const item of arr) {
      if (typeof item !== 'string') return false;
      parseMove(item);
    }
    return true;
  } catch {
    return false;
  }
}

export function savePersistedState(
  data: PersistedCubeData,
  storage: Storage | null = getDefaultStorage()
): void {
  if (!storage) return;
  try {
    storage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    // Ignore quota / private browsing errors
  }
}

export function loadPersistedState(
  storage: Storage | null = getDefaultStorage()
): PersistedCubeData | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<PersistedCubeData>;
    if (!parsed || parsed.version !== 1) return null;
    if (!isValidCubeState(parsed.cubeState)) return null;
    if (!isValidMoveArray(parsed.history) || !isValidMoveArray(parsed.redoStack)) return null;

    const moveCount =
      typeof parsed.moveCount === 'number' && Number.isFinite(parsed.moveCount) && parsed.moveCount >= 0
        ? Math.floor(parsed.moveCount)
        : 0;
    const animationSpeed =
      typeof parsed.animationSpeed === 'number' &&
      parsed.animationSpeed >= 0.25 &&
      parsed.animationSpeed <= 4
        ? parsed.animationSpeed
        : 1;
    const keymapMode: KeymapMode =
      parsed.keymapMode === 'ergonomic' ? 'ergonomic' : 'beginner';
    const cubeSkin: CubeSkinId =
      parsed.cubeSkin === 'stickerless' || parsed.cubeSkin === 'frosted'
        ? parsed.cubeSkin
        : 'obsidian';
    const scrambleDepth =
      typeof parsed.scrambleDepth === 'number' &&
      Number.isFinite(parsed.scrambleDepth) &&
      parsed.scrambleDepth >= 1 &&
      parsed.scrambleDepth <= 40
        ? Math.floor(parsed.scrambleDepth)
        : 20;

    return {
      version: 1,
      cubeState: parsed.cubeState,
      history: parsed.history,
      redoStack: parsed.redoStack,
      moveCount,
      selectedSolverId: typeof parsed.selectedSolverId === 'string' ? parsed.selectedSolverId : 'kociemba',
      soundEnabled: typeof parsed.soundEnabled === 'boolean' ? parsed.soundEnabled : true,
      animationSpeed,
      solverPanelCollapsed: Boolean(parsed.solverPanelCollapsed),
      keymapMode,
      cubeSkin,
      colorblindMode: Boolean(parsed.colorblindMode),
      showNetMap: Boolean(parsed.showNetMap),
      scrambleDepth,
    };
  } catch {
    return null;
  }
}

export function clearPersistedState(storage: Storage | null = getDefaultStorage()): void {
  if (!storage) return;
  try {
    storage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore storage access errors
  }
}
