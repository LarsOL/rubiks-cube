import { create } from 'zustand';
import {
  applyMove,
  cloneCubeState,
  createSolvedCube,
  generateScramble,
  invertMove,
  isCubeSolved,
  parseMove,
} from '../core/cubeEngine';
import { DrillId, generateDrillMoves } from '../core/drills';
import { parseShareHash } from '../core/shareUrl';
import { computeFocusPoseForMove } from '../components/turnGuidance';
import {
  CameraPreset,
  CameraPresetId,
  CubeSkinId,
  CubeState,
  KeymapMode,
  MoveNotation,
} from '../core/types';
import { mapViewMoveToWorld, ViewFaceMap } from '../core/viewMapping';
import { solverRegistry, SolverResult } from '../solvers';
import { playSolvedChime, playTurnClick } from '../utils/sound';
import { loadPersistedState, savePersistedState } from './persistence';

export const CAMERA_PRESETS: CameraPreset[] = [
  { id: 'iso', label: 'Isometric', shortLabel: 'ISO', position: [6.6, 5.2, 7.0], up: [0, 1, 0] },
  { id: 'front', label: 'Front (Green)', shortLabel: 'F', position: [0, 0, 9.5], up: [0, 1, 0] },
  { id: 'back', label: 'Back (Blue)', shortLabel: 'B', position: [0, 0, -9.5], up: [0, 1, 0] },
  { id: 'top', label: 'Top (White)', shortLabel: 'U', position: [0, 9.5, 0], up: [0, 0, -1] },
  { id: 'bottom', label: 'Bottom (Yellow)', shortLabel: 'D', position: [0, -9.5, 0], up: [0, 0, 1] },
  { id: 'left', label: 'Left (Orange)', shortLabel: 'L', position: [-9.5, 0, 0], up: [0, 1, 0] },
  { id: 'right', label: 'Right (Red)', shortLabel: 'R', position: [9.5, 0, 0], up: [0, 1, 0] },
  { id: 'iso-back', label: 'Back Iso', shortLabel: 'B-ISO', position: [-6.6, -4.4, -7.0], up: [0, 1, 0] },
  { id: 'upside-down', label: 'Upside Down', shortLabel: '180°', position: [6.6, -5.2, 7.0], up: [0, -1, 0] },
];

export const DEFAULT_VIEW_FACES: ViewFaceMap = {
  U: 'U',
  D: 'D',
  R: 'R',
  L: 'L',
  F: 'F',
  B: 'B',
};

export interface HintState {
  solverId: string;
  solverName: string;
  stage: string;
  title: string;
  explanation: string;
  nextMove: MoveNotation;
  algorithmName?: string;
  moveRevealed: boolean;
  remainingMoves: number;
}

export interface CameraNudge {
  id: number;
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
}

export interface QueuedMove {
  notation: MoveNotation;
  durationMs: number;
  source: 'manual' | 'scramble' | 'solver' | 'undo' | 'redo' | 'hint';
  /** When source === 'solver', tracks which solver step & move index this belongs to */
  solverAdvance?: 'forward' | 'backward';
}

interface CubeStore {
  cubeState: CubeState;
  isSolved: boolean;

  /** Currently animating move */
  activeMove: QueuedMove | null;
  /** Upcoming queued moves */
  moveQueue: QueuedMove[];

  /** Manual / overall move history for undo & redo */
  history: MoveNotation[];
  redoStack: MoveNotation[];
  moveCount: number;

  /** Camera preset & 360° orientation */
  cameraPreset: CameraPresetId;
  cameraTransitionNonce: number;
  cameraNudge: CameraNudge | null;
  cameraCustomTarget: {
    id: number;
    position: [number, number, number];
    up: [number, number, number];
  } | null;
  cameraViewFaces: ViewFaceMap;

  /** Settings */
  soundEnabled: boolean;
  animationSpeed: number; // 0.5x to 4x multiplier (default 1)
  showShortcutsModal: boolean;
  solverPanelCollapsed: boolean;
  keymapMode: KeymapMode;
  cubeSkin: CubeSkinId;
  colorblindMode: boolean;
  showNetMap: boolean;
  scrambleDepth: number;

  /** Pluggable Solver & Hint state */
  selectedSolverId: string;
  isSolving: boolean;
  solverError: string | null;
  solution: SolverResult | null;
  /** Snapshot captured when solution was computed, enabling clean E2E replay */
  solutionStartCube: CubeState | null;
  solutionStartHistory: MoveNotation[];
  solutionStartMoveCount: number;
  /** Flat index into solution.allMoves representing how many solution moves have been executed */
  solutionMoveCursor: number;
  isAutoPlaying: boolean;
  hint: HintState | null;

  /** Actions */
  enqueueManualMove: (notation: MoveNotation) => void;
  enqueueViewRelativeMove: (localNotation: MoveNotation) => void;
  scramble: (length?: number) => void;
  startDrill: (drillId: DrillId) => void;
  runAlgorithm: (
    moves: MoveNotation[],
    mode: 'animate' | 'step-guide',
    title?: string
  ) => void;
  applyShareHash: (hash: string) => boolean;
  resetCube: () => void;
  undo: () => void;
  redo: () => void;
  completeActiveMove: () => void;

  /** Camera */
  selectCameraPreset: (preset: CameraPresetId) => void;
  nudgeCamera: (yawDeg: number, pitchDeg: number, rollDeg?: number) => void;
  flipCameraUpsideDown: () => void;
  focusActiveGuidedMove: () => void;
  setCameraViewFaces: (faces: ViewFaceMap) => void;

  /** Settings */
  toggleSound: () => void;
  setAnimationSpeed: (speed: number) => void;
  setShowShortcutsModal: (show: boolean) => void;
  setSolverPanelCollapsed: (collapsed: boolean) => void;
  setKeymapMode: (mode: KeymapMode) => void;
  setCubeSkin: (skin: CubeSkinId) => void;
  toggleColorblindMode: () => void;
  toggleNetMap: () => void;
  setScrambleDepth: (depth: number) => void;

  /** Solver & Hints */
  setSelectedSolverId: (id: string) => void;
  computeSolution: () => Promise<void>;
  clearSolution: () => void;
  requestHint: () => Promise<void>;
  revealHintMove: () => void;
  executeHintMove: () => void;
  dismissHint: () => void;
  stepForward: () => void;
  stepBackward: () => void;
  stepNextStage: () => void;
  toggleAutoPlay: () => void;
  stopAutoPlay: () => void;
  replaySolution: () => void;
}

function getDuration(baseMs: number, speed: number, isDouble: boolean): number {
  const scaled = baseMs / Math.max(0.4, speed);
  return Math.round(isDouble ? scaled * 1.32 : scaled);
}

const hydrated = loadPersistedState();
const initialCube = hydrated?.cubeState ?? createSolvedCube();
const initialSolverId =
  hydrated?.selectedSolverId && solverRegistry.get(hydrated.selectedSolverId)
    ? hydrated.selectedSolverId
    : solverRegistry.getDefault().id;

let nudgeNonce = 0;

export const useCubeStore = create<CubeStore>((set, get) => {
  const persistNow = () => {
    const s = get();
    savePersistedState({
      version: 1,
      cubeState: s.cubeState,
      history: s.history,
      redoStack: s.redoStack,
      moveCount: s.moveCount,
      selectedSolverId: s.selectedSolverId,
      soundEnabled: s.soundEnabled,
      animationSpeed: s.animationSpeed,
      solverPanelCollapsed: s.solverPanelCollapsed,
      keymapMode: s.keymapMode,
      cubeSkin: s.cubeSkin,
      colorblindMode: s.colorblindMode,
      showNetMap: s.showNetMap,
      scrambleDepth: s.scrambleDepth,
    });
  };

  const pumpQueue = () => {
    const state = get();
    if (state.activeMove || state.moveQueue.length === 0) return;

    const [next, ...rest] = state.moveQueue;
    if (state.soundEnabled) {
      playTurnClick(parseMove(next.notation).isDouble);
    }
    set({ activeMove: next, moveQueue: rest });
  };

  return {
    cubeState: initialCube,
    isSolved: isCubeSolved(initialCube),
    activeMove: null,
    moveQueue: [],
    history: hydrated?.history ?? [],
    redoStack: hydrated?.redoStack ?? [],
    moveCount: hydrated?.moveCount ?? 0,

    cameraPreset: 'iso',
    cameraTransitionNonce: 0,
    cameraNudge: null,
    cameraCustomTarget: null,
    cameraViewFaces: { ...DEFAULT_VIEW_FACES },

    soundEnabled: hydrated?.soundEnabled ?? true,
    animationSpeed: hydrated?.animationSpeed ?? 1,
    showShortcutsModal: false,
    solverPanelCollapsed: hydrated?.solverPanelCollapsed ?? false,
    keymapMode: hydrated?.keymapMode ?? 'beginner',
    cubeSkin: hydrated?.cubeSkin ?? 'obsidian',
    colorblindMode: hydrated?.colorblindMode ?? false,
    showNetMap: hydrated?.showNetMap ?? false,
    scrambleDepth: hydrated?.scrambleDepth ?? 20,

    selectedSolverId: initialSolverId,
    isSolving: false,
    solverError: null,
    solution: null,
    solutionStartCube: null,
    solutionStartHistory: [],
    solutionStartMoveCount: 0,
    solutionMoveCursor: 0,
    isAutoPlaying: false,
    hint: null,

    enqueueManualMove: (notation) => {
      const { animationSpeed, solution, solutionMoveCursor, moveQueue, activeMove } = get();
      const parsed = parseMove(notation);

      // If a solution plan is active and the user manually performs the EXACT next expected move,
      // advance the solver cursor seamlessly! Otherwise invalidate the stale solution.
      let nextSolution = solution;
      let nextCursor = solutionMoveCursor;
      let solverAdvance: 'forward' | undefined;

      if (solution && moveQueue.length === 0 && !activeMove) {
        const expected = solution.allMoves[solutionMoveCursor];
        if (expected === notation) {
          solverAdvance = 'forward';
        } else {
          nextSolution = null;
          nextCursor = 0;
        }
      } else if (solution) {
        nextSolution = null;
        nextCursor = 0;
      }

      const item: QueuedMove = {
        notation,
        durationMs: getDuration(185, animationSpeed, parsed.isDouble),
        source: solverAdvance ? 'solver' : 'manual',
        solverAdvance,
      };

      // Interrupt any unstarted queued solver moves immediately so user takes control cleanly
      set((s) => ({
        moveQueue: [...s.moveQueue.filter((m) => m.source !== 'solver'), item],
        redoStack: [],
        solution: nextSolution,
        solutionStartCube: nextSolution ? s.solutionStartCube : null,
        solutionStartHistory: nextSolution ? s.solutionStartHistory : [],
        solutionStartMoveCount: nextSolution ? s.solutionStartMoveCount : 0,
        solutionMoveCursor: nextCursor,
        hint: null,
        isAutoPlaying: false,
        solverError: null,
      }));
      pumpQueue();
    },

    enqueueViewRelativeMove: (localNotation) => {
      const worldNotation = mapViewMoveToWorld(localNotation, get().cameraViewFaces);
      get().enqueueManualMove(worldNotation);
    },

    scramble: (length) => {
      const { animationSpeed, scrambleDepth } = get();
      const targetLen = Math.max(1, Math.min(40, Math.floor(length ?? scrambleDepth)));
      const moves = generateScramble(targetLen);
      const queued: QueuedMove[] = moves.map((notation) => ({
        notation,
        durationMs: getDuration(80, Math.max(animationSpeed, 1), parseMove(notation).isDouble),
        source: 'scramble',
      }));

      set({
        cubeState: createSolvedCube(),
        isSolved: true,
        activeMove: null,
        moveQueue: queued,
        history: [],
        redoStack: [],
        moveCount: 0,
        solution: null,
        solutionStartCube: null,
        solutionStartHistory: [],
        solutionStartMoveCount: 0,
        solutionMoveCursor: 0,
        hint: null,
        isAutoPlaying: false,
        solverError: null,
      });
      pumpQueue();
    },

    startDrill: (drillId) => {
      const { animationSpeed } = get();
      const moves = generateDrillMoves(drillId);
      const queued: QueuedMove[] = moves.map((notation) => ({
        notation,
        durationMs: getDuration(75, Math.max(animationSpeed, 1), parseMove(notation).isDouble),
        source: 'scramble',
      }));

      set({
        cubeState: createSolvedCube(),
        isSolved: true,
        activeMove: null,
        moveQueue: queued,
        history: [],
        redoStack: [],
        moveCount: 0,
        solution: null,
        solutionStartCube: null,
        solutionStartHistory: [],
        solutionStartMoveCount: 0,
        solutionMoveCursor: 0,
        hint: null,
        isAutoPlaying: false,
        solverError: null,
      });
      pumpQueue();
    },

    runAlgorithm: (moves, mode, title = 'Custom Algorithm') => {
      if (moves.length === 0) return;
      const { animationSpeed, cubeState, history, moveCount } = get();

      if (mode === 'step-guide') {
        const result: SolverResult = {
          solverId: 'custom-algorithm',
          solverName: 'Algorithm Runner',
          steps: [
            {
              id: 'alg-1',
              stage: 'Algorithm Practice',
              title,
              explanation: `Step through or auto-play this ${moves.length}-move sequence.`,
              moves,
              algorithmName: moves.join(' '),
            },
          ],
          allMoves: [...moves],
          computeTimeMs: 0,
          summary: `Loaded ${moves.length}-move algorithm into the step player.`,
        };

        set({
          solution: result,
          solutionStartCube: cloneCubeState(cubeState),
          solutionStartHistory: [...history],
          solutionStartMoveCount: moveCount,
          solutionMoveCursor: 0,
          hint: null,
          isAutoPlaying: false,
          solverError: null,
        });
        return;
      }

      const queued: QueuedMove[] = moves.map((notation) => ({
        notation,
        durationMs: getDuration(195, animationSpeed, parseMove(notation).isDouble),
        source: 'manual',
      }));

      set((s) => ({
        moveQueue: [...s.moveQueue.filter((m) => m.source !== 'solver'), ...queued],
        redoStack: [],
        solution: null,
        solutionStartCube: null,
        solutionStartHistory: [],
        solutionStartMoveCount: 0,
        solutionMoveCursor: 0,
        hint: null,
        isAutoPlaying: false,
        solverError: null,
      }));
      pumpQueue();
    },

    applyShareHash: (hash) => {
      const parsed = parseShareHash(hash);
      if (!parsed) return false;

      set((s) => ({
        cubeState: parsed.cubeState ?? s.cubeState,
        isSolved: parsed.cubeState ? isCubeSolved(parsed.cubeState) : s.isSolved,
        cubeSkin: parsed.skin ?? s.cubeSkin,
        colorblindMode: parsed.colorblind ?? s.colorblindMode,
        activeMove: null,
        moveQueue: [],
        history: parsed.alg ? [...parsed.alg] : [],
        redoStack: [],
        moveCount: parsed.alg ? parsed.alg.length : 0,
        solution: null,
        solutionStartCube: null,
        solutionStartHistory: [],
        solutionStartMoveCount: 0,
        solutionMoveCursor: 0,
        hint: null,
        isAutoPlaying: false,
        solverError: null,
      }));
      persistNow();
      return true;
    },

    resetCube: () => {
      set({
        cubeState: createSolvedCube(),
        isSolved: true,
        activeMove: null,
        moveQueue: [],
        history: [],
        redoStack: [],
        moveCount: 0,
        solution: null,
        solutionMoveCursor: 0,
        hint: null,
        isAutoPlaying: false,
        solverError: null,
      });
      persistNow();
    },

    undo: () => {
      const {
        history,
        activeMove,
        moveQueue,
        animationSpeed,
        solution,
        solutionMoveCursor,
        isAutoPlaying,
      } = get();

      // If auto-playing, first pause cleanly so the user can step back once current turn settles
      if (isAutoPlaying) {
        set({ isAutoPlaying: false, moveQueue: moveQueue.filter((m) => m.source !== 'solver') });
        if (activeMove) return;
      }

      if (history.length === 0 || activeMove || get().moveQueue.length > 0) return;

      const lastMove = history[history.length - 1];

      // If a solution is active and the last move was the previous solution move,
      // keep the solution intact and step the cursor back so the user can resume seamlessly!
      const matchesPrevSolutionMove =
        solution !== null &&
        solutionMoveCursor > 0 &&
        solution.allMoves[solutionMoveCursor - 1] === lastMove;

      const inv = invertMove(lastMove);
      const item: QueuedMove = {
        notation: inv,
        durationMs: getDuration(165, animationSpeed, parseMove(inv).isDouble),
        source: matchesPrevSolutionMove ? 'solver' : 'undo',
        solverAdvance: matchesPrevSolutionMove ? 'backward' : undefined,
      };

      set({
        history: matchesPrevSolutionMove ? history : history.slice(0, -1),
        redoStack: matchesPrevSolutionMove ? get().redoStack : [lastMove, ...get().redoStack],
        moveQueue: [item],
        solution: matchesPrevSolutionMove ? solution : null,
        solutionStartCube: matchesPrevSolutionMove ? get().solutionStartCube : null,
        solutionStartHistory: matchesPrevSolutionMove ? get().solutionStartHistory : [],
        solutionStartMoveCount: matchesPrevSolutionMove ? get().solutionStartMoveCount : 0,
        solutionMoveCursor: matchesPrevSolutionMove ? solutionMoveCursor : 0,
        hint: null,
        isAutoPlaying: false,
      });
      pumpQueue();
    },

    redo: () => {
      const { redoStack, activeMove, moveQueue, animationSpeed } = get();
      if (redoStack.length === 0 || activeMove || moveQueue.length > 0) return;

      const [nextMove, ...rest] = redoStack;
      const item: QueuedMove = {
        notation: nextMove,
        durationMs: getDuration(165, animationSpeed, parseMove(nextMove).isDouble),
        source: 'redo',
      };

      set({
        redoStack: rest,
        moveQueue: [item],
        solution: null,
        solutionMoveCursor: 0,
        hint: null,
        isAutoPlaying: false,
      });
      pumpQueue();
    },

    completeActiveMove: () => {
      const state = get();
      const finished = state.activeMove;
      if (!finished) return;

      const nextCube = applyMove(state.cubeState, finished.notation);
      const solvedNow = isCubeSolved(nextCube);
      const wasSolved = state.isSolved;

      let nextHistory = state.history;
      let nextMoveCount = state.moveCount;
      let nextCursor = state.solutionMoveCursor;

      if (finished.source === 'manual' || finished.source === 'redo' || finished.source === 'hint') {
        nextHistory = [...state.history, finished.notation];
        nextMoveCount = state.moveCount + 1;
      } else if (finished.source === 'undo') {
        nextMoveCount = Math.max(0, state.moveCount - 1);
      } else if (finished.source === 'solver') {
        if (finished.solverAdvance === 'forward') {
          nextCursor = state.solutionMoveCursor + 1;
          nextHistory = [...state.history, finished.notation];
          nextMoveCount = state.moveCount + 1;
        } else if (finished.solverAdvance === 'backward') {
          nextCursor = Math.max(0, state.solutionMoveCursor - 1);
          nextHistory = state.history.slice(0, -1);
          nextMoveCount = Math.max(0, state.moveCount - 1);
        }
      }

      const reachedEndOfSolution =
        state.solution !== null && nextCursor >= state.solution.allMoves.length;

      if (solvedNow && !wasSolved && finished.source !== 'scramble' && state.soundEnabled) {
        playSolvedChime();
      }

      set({
        cubeState: nextCube,
        isSolved: solvedNow,
        activeMove: null,
        history: nextHistory,
        moveCount: nextMoveCount,
        solutionMoveCursor: nextCursor,
        hint: finished.source === 'hint' ? null : state.hint,
        isAutoPlaying: reachedEndOfSolution ? false : state.isAutoPlaying,
      });

      const after = get();
      // Persist once the current batch finishes (avoids writing localStorage 20x during a scramble)
      if (after.moveQueue.length === 0) {
        persistNow();
      }

      // Continue queued moves or auto-play next solver move
      if (after.moveQueue.length > 0) {
        pumpQueue();
      } else if (
        after.isAutoPlaying &&
        after.solution &&
        after.solutionMoveCursor < after.solution.allMoves.length
      ) {
        const nextNotation = after.solution.allMoves[after.solutionMoveCursor];
        const item: QueuedMove = {
          notation: nextNotation,
          durationMs: getDuration(260, after.animationSpeed, parseMove(nextNotation).isDouble),
          source: 'solver',
          solverAdvance: 'forward',
        };
        set({ moveQueue: [item] });
        pumpQueue();
      }
    },

    selectCameraPreset: (preset) => {
      set((s) => ({
        cameraPreset: preset,
        cameraTransitionNonce: s.cameraTransitionNonce + 1,
      }));
    },

    nudgeCamera: (yawDeg, pitchDeg, rollDeg = 0) => {
      set({
        cameraNudge: {
          id: ++nudgeNonce,
          yawDeg,
          pitchDeg,
          rollDeg,
        },
      });
    },

    flipCameraUpsideDown: () => {
      set({
        cameraNudge: {
          id: ++nudgeNonce,
          yawDeg: 0,
          pitchDeg: 0,
          rollDeg: 180,
        },
      });
    },

    focusActiveGuidedMove: () => {
      const { solution, solutionMoveCursor, hint } = get();
      let notation: MoveNotation | null = null;
      if (solution && solutionMoveCursor < solution.allMoves.length) {
        notation = solution.allMoves[solutionMoveCursor];
      } else if (hint) {
        notation = hint.nextMove;
      }
      if (!notation) return;

      const pose = computeFocusPoseForMove(parseMove(notation));
      set({
        cameraCustomTarget: {
          id: ++nudgeNonce,
          position: pose.position,
          up: pose.up,
        },
      });
    },

    setCameraViewFaces: (faces) => {
      const prev = get().cameraViewFaces;
      if (
        prev.F === faces.F &&
        prev.U === faces.U &&
        prev.R === faces.R &&
        prev.L === faces.L &&
        prev.D === faces.D &&
        prev.B === faces.B
      ) {
        return;
      }
      set({ cameraViewFaces: faces });
    },

    toggleSound: () => {
      set((s) => ({ soundEnabled: !s.soundEnabled }));
      persistNow();
    },

    setAnimationSpeed: (speed) => {
      set({ animationSpeed: speed });
      persistNow();
    },

    setShowShortcutsModal: (show) => set({ showShortcutsModal: show }),

    setSolverPanelCollapsed: (collapsed) => {
      set({ solverPanelCollapsed: collapsed });
      persistNow();
    },

    setKeymapMode: (mode) => {
      set({ keymapMode: mode });
      persistNow();
    },

    setCubeSkin: (skin) => {
      set({ cubeSkin: skin });
      persistNow();
    },

    toggleColorblindMode: () => {
      set((s) => ({ colorblindMode: !s.colorblindMode }));
      persistNow();
    },

    toggleNetMap: () => {
      set((s) => ({ showNetMap: !s.showNetMap }));
      persistNow();
    },

    setScrambleDepth: (depth) => {
      const clamped = Math.max(1, Math.min(40, Math.floor(Number.isFinite(depth) ? depth : 20)));
      set({ scrambleDepth: clamped });
      persistNow();
    },

    setSelectedSolverId: (id) => {
      set({
        selectedSolverId: id,
        solution: null,
        solutionMoveCursor: 0,
        hint: null,
        isAutoPlaying: false,
        solverError: null,
      });
      persistNow();
    },

    computeSolution: async () => {
      const { selectedSolverId, cubeState, activeMove, moveQueue } = get();
      if (activeMove || moveQueue.length > 0) return;

      const plugin = solverRegistry.get(selectedSolverId);
      if (!plugin) {
        set({ solverError: `Solver "${selectedSolverId}" not found.` });
        return;
      }

      set({ isSolving: true, solverError: null, isAutoPlaying: false, hint: null });
      try {
        const result = await plugin.solve(cubeState);
        const cur = get();
        set({
          solution: result,
          solutionStartCube: cloneCubeState(cur.cubeState),
          solutionStartHistory: [...cur.history],
          solutionStartMoveCount: cur.moveCount,
          solutionMoveCursor: 0,
          isSolving: false,
        });
      } catch (err) {
        set({
          isSolving: false,
          solverError: err instanceof Error ? err.message : 'Failed to compute solution.',
        });
      }
    },

    clearSolution: () =>
      set({
        solution: null,
        solutionStartCube: null,
        solutionStartHistory: [],
        solutionStartMoveCount: 0,
        solutionMoveCursor: 0,
        isAutoPlaying: false,
        solverError: null,
      }),

    requestHint: async () => {
      const { selectedSolverId, cubeState, activeMove, moveQueue, isSolved } = get();
      if (isSolved || activeMove || moveQueue.length > 0) return;

      const plugin = solverRegistry.get(selectedSolverId);
      if (!plugin) {
        set({ solverError: `Solver "${selectedSolverId}" not found.` });
        return;
      }

      set({ isSolving: true, solverError: null, isAutoPlaying: false, solution: null, solutionMoveCursor: 0 });
      try {
        const result = await plugin.solve(cubeState);
        const firstStep = result.steps[0];
        const firstMove = result.allMoves[0];

        if (!firstStep || !firstMove) {
          set({ isSolving: false, hint: null });
          return;
        }

        set({
          isSolving: false,
          hint: {
            solverId: result.solverId,
            solverName: result.solverName,
            stage: firstStep.stage,
            title: firstStep.title,
            explanation: firstStep.explanation,
            nextMove: firstMove,
            algorithmName: firstStep.algorithmName,
            moveRevealed: false,
            remainingMoves: result.allMoves.length,
          },
        });
      } catch (err) {
        set({
          isSolving: false,
          solverError: err instanceof Error ? err.message : 'Failed to compute hint.',
        });
      }
    },

    revealHintMove: () => {
      const { hint } = get();
      if (!hint) return;
      set({ hint: { ...hint, moveRevealed: true } });
    },

    executeHintMove: () => {
      const { hint, activeMove, moveQueue, animationSpeed } = get();
      if (!hint || activeMove || moveQueue.length > 0) return;

      const notation = hint.nextMove;
      const item: QueuedMove = {
        notation,
        durationMs: getDuration(235, animationSpeed, parseMove(notation).isDouble),
        source: 'hint',
      };
      set({ moveQueue: [item], redoStack: [], isAutoPlaying: false });
      pumpQueue();
    },

    dismissHint: () => set({ hint: null }),

    stepForward: () => {
      const { solution, solutionMoveCursor, activeMove, moveQueue, animationSpeed } = get();
      if (!solution || activeMove || moveQueue.length > 0) return;
      if (solutionMoveCursor >= solution.allMoves.length) return;

      const notation = solution.allMoves[solutionMoveCursor];
      const item: QueuedMove = {
        notation,
        durationMs: getDuration(235, animationSpeed, parseMove(notation).isDouble),
        source: 'solver',
        solverAdvance: 'forward',
      };
      set({ moveQueue: [item], isAutoPlaying: false });
      pumpQueue();
    },

    stepBackward: () => {
      const { solution, solutionMoveCursor, activeMove, moveQueue, animationSpeed } = get();
      if (!solution || activeMove || moveQueue.length > 0) return;
      if (solutionMoveCursor <= 0) return;

      const prevNotation = solution.allMoves[solutionMoveCursor - 1];
      const inv = invertMove(prevNotation);
      const item: QueuedMove = {
        notation: inv,
        durationMs: getDuration(210, animationSpeed, parseMove(inv).isDouble),
        source: 'solver',
        solverAdvance: 'backward',
      };
      set({ moveQueue: [item], isAutoPlaying: false });
      pumpQueue();
    },

    stepNextStage: () => {
      const { solution, solutionMoveCursor, activeMove, moveQueue, animationSpeed } = get();
      if (!solution || activeMove || moveQueue.length > 0) return;
      if (solutionMoveCursor >= solution.allMoves.length) return;

      let offset = 0;
      for (const step of solution.steps) {
        const end = offset + step.moves.length;
        if (solutionMoveCursor < end) {
          const remaining = solution.allMoves.slice(solutionMoveCursor, end);
          const queued: QueuedMove[] = remaining.map((notation) => ({
            notation,
            durationMs: getDuration(200, animationSpeed, parseMove(notation).isDouble),
            source: 'solver',
            solverAdvance: 'forward',
          }));
          set({ moveQueue: queued, isAutoPlaying: false });
          pumpQueue();
          return;
        }
        offset = end;
      }
    },

    toggleAutoPlay: () => {
      const { solution, solutionMoveCursor, isAutoPlaying, activeMove, moveQueue, animationSpeed } =
        get();
      if (!solution || solutionMoveCursor >= solution.allMoves.length) return;

      if (isAutoPlaying) {
        set((s) => ({
          isAutoPlaying: false,
          moveQueue: s.moveQueue.filter((m) => m.source !== 'solver'),
        }));
        return;
      }

      set({ isAutoPlaying: true });
      if (!activeMove && moveQueue.length === 0) {
        const notation = solution.allMoves[solutionMoveCursor];
        const item: QueuedMove = {
          notation,
          durationMs: getDuration(260, animationSpeed, parseMove(notation).isDouble),
          source: 'solver',
          solverAdvance: 'forward',
        };
        set({ moveQueue: [item] });
        pumpQueue();
      }
    },

    stopAutoPlay: () =>
      set((s) => ({
        isAutoPlaying: false,
        moveQueue: s.moveQueue.filter((m) => m.source !== 'solver'),
      })),

    replaySolution: () => {
      const {
        solution,
        solutionStartCube,
        solutionStartHistory,
        solutionStartMoveCount,
        animationSpeed,
      } = get();
      if (!solution || !solutionStartCube || solution.allMoves.length === 0) return;

      const restoredCube = cloneCubeState(solutionStartCube);
      const firstNotation = solution.allMoves[0];
      const firstItem: QueuedMove = {
        notation: firstNotation,
        durationMs: getDuration(260, animationSpeed, parseMove(firstNotation).isDouble),
        source: 'solver',
        solverAdvance: 'forward',
      };

      set({
        cubeState: restoredCube,
        isSolved: isCubeSolved(restoredCube),
        activeMove: null,
        moveQueue: [firstItem],
        history: [...solutionStartHistory],
        redoStack: [],
        moveCount: solutionStartMoveCount,
        solutionMoveCursor: 0,
        isAutoPlaying: true,
        hint: null,
      });
      persistNow();
      pumpQueue();
    },
  };
});
