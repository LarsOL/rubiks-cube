import { beforeEach, describe, expect, it } from 'vitest';
import { applyMoves, createSolvedCube, isCubeSolved } from '../core/cubeEngine';
import { useCubeStore } from './useCubeStore';

/** Synchronously flushes every queued/active move animation in the store */
function drainAnimations(maxSteps = 500) {
  let steps = 0;
  while (useCubeStore.getState().activeMove !== null && steps < maxSteps) {
    useCubeStore.getState().completeActiveMove();
    steps++;
  }
}

describe('useCubeStore', () => {
  beforeEach(() => {
    useCubeStore.getState().resetCube();
    useCubeStore.setState({
      soundEnabled: false,
      animationSpeed: 1,
      cameraPreset: 'iso',
      cameraTransitionNonce: 0,
      showShortcutsModal: false,
      solverPanelCollapsed: false,
      selectedSolverId: 'beginner-lbl',
    });
  });

  it('queues manual moves, commits them cleanly, and updates moveCount & history', () => {
    const store = useCubeStore.getState();
    store.enqueueManualMove('R');
    store.enqueueManualMove('U');

    expect(useCubeStore.getState().activeMove?.notation).toBe('R');
    expect(useCubeStore.getState().moveQueue).toHaveLength(1);

    drainAnimations();

    const after = useCubeStore.getState();
    expect(after.activeMove).toBeNull();
    expect(after.moveQueue).toHaveLength(0);
    expect(after.moveCount).toBe(2);
    expect(after.history).toEqual(['R', 'U']);
    expect(after.isSolved).toBe(false);
  });

  it('supports undo and redo accurately and clears redo stack on new manual move', () => {
    const store = useCubeStore.getState();
    store.enqueueManualMove('R');
    store.enqueueManualMove("F'");
    drainAnimations();

    expect(useCubeStore.getState().moveCount).toBe(2);

    // Undo F'
    useCubeStore.getState().undo();
    drainAnimations();
    expect(useCubeStore.getState().history).toEqual(['R']);
    expect(useCubeStore.getState().redoStack).toEqual(["F'"]);
    expect(useCubeStore.getState().moveCount).toBe(1);

    // Undo R -> back to solved
    useCubeStore.getState().undo();
    drainAnimations();
    expect(useCubeStore.getState().isSolved).toBe(true);
    expect(useCubeStore.getState().moveCount).toBe(0);
    expect(useCubeStore.getState().redoStack).toEqual(['R', "F'"]);

    // Redo R
    useCubeStore.getState().redo();
    drainAnimations();
    expect(useCubeStore.getState().history).toEqual(['R']);
    expect(useCubeStore.getState().moveCount).toBe(1);
    expect(useCubeStore.getState().redoStack).toEqual(["F'"]);

    // New manual move clears remaining redo stack
    useCubeStore.getState().enqueueManualMove('U');
    drainAnimations();
    expect(useCubeStore.getState().redoStack).toEqual([]);
  });

  it('scrambles cleanly and resets back to solved state', () => {
    useCubeStore.getState().scramble(15);
    expect(useCubeStore.getState().activeMove).not.toBeNull();
    expect(useCubeStore.getState().moveQueue).toHaveLength(14);

    drainAnimations();
    expect(useCubeStore.getState().isSolved).toBe(false);
    expect(useCubeStore.getState().moveCount).toBe(0); // Scramble does not count as user solve moves

    useCubeStore.getState().resetCube();
    expect(useCubeStore.getState().isSolved).toBe(true);
    expect(useCubeStore.getState().history).toEqual([]);
  });

  it('updates camera presets, transition nonce, and UI settings', () => {
    useCubeStore.getState().selectCameraPreset('top');
    expect(useCubeStore.getState().cameraPreset).toBe('top');
    expect(useCubeStore.getState().cameraTransitionNonce).toBe(1);

    // Re-selecting the same preset still bumps nonce so camera re-centers after manual orbit
    useCubeStore.getState().selectCameraPreset('top');
    expect(useCubeStore.getState().cameraTransitionNonce).toBe(2);

    useCubeStore.getState().toggleSound();
    expect(useCubeStore.getState().soundEnabled).toBe(true);
    useCubeStore.getState().setAnimationSpeed(2);
    expect(useCubeStore.getState().animationSpeed).toBe(2);
    useCubeStore.getState().setShowShortcutsModal(true);
    expect(useCubeStore.getState().showShortcutsModal).toBe(true);
    useCubeStore.getState().setSolverPanelCollapsed(true);
    expect(useCubeStore.getState().solverPanelCollapsed).toBe(true);
  });

  it('computes solution and supports stepForward, stepBackward, stepNextStage, and autoPlay to solved', async () => {
    // Set a known scrambled cube directly
    const scrambled = applyMoves(createSolvedCube(), ['R', 'U', "F'", 'L2', 'D']);
    useCubeStore.setState({ cubeState: scrambled, isSolved: false });

    await useCubeStore.getState().computeSolution();
    const sol = useCubeStore.getState().solution;
    expect(sol).not.toBeNull();
    expect(sol!.allMoves.length).toBeGreaterThan(0);
    expect(useCubeStore.getState().solutionMoveCursor).toBe(0);

    // Step forward 1 move
    useCubeStore.getState().stepForward();
    drainAnimations();
    expect(useCubeStore.getState().solutionMoveCursor).toBe(1);

    // Step backward 1 move
    useCubeStore.getState().stepBackward();
    drainAnimations();
    expect(useCubeStore.getState().solutionMoveCursor).toBe(0);

    // Step through entire first stage/step
    const firstStepLen = sol!.steps[0].moves.length;
    useCubeStore.getState().stepNextStage();
    drainAnimations();
    expect(useCubeStore.getState().solutionMoveCursor).toBe(firstStepLen);

    // Auto-play the remainder until solved
    useCubeStore.getState().toggleAutoPlay();
    expect(useCubeStore.getState().isAutoPlaying).toBe(true);
    drainAnimations(1000);

    expect(useCubeStore.getState().isAutoPlaying).toBe(false);
    expect(useCubeStore.getState().solutionMoveCursor).toBe(sol!.allMoves.length);
    expect(useCubeStore.getState().isSolved).toBe(true);
    expect(isCubeSolved(useCubeStore.getState().cubeState)).toBe(true);
  });

  it('advances solver cursor when user manually executes the exact hinted move, and invalidates on mismatch', async () => {
    const scrambled = applyMoves(createSolvedCube(), ['R', 'U', "F'"]);
    useCubeStore.setState({ cubeState: scrambled, isSolved: false });

    await useCubeStore.getState().computeSolution();
    const sol = useCubeStore.getState().solution!;
    const expectedFirst = sol.allMoves[0];

    // User manually executes the exact next move from the solution guide
    useCubeStore.getState().enqueueManualMove(expectedFirst);
    drainAnimations();
    expect(useCubeStore.getState().solution).not.toBeNull();
    expect(useCubeStore.getState().solutionMoveCursor).toBe(1);

    // User executes an off-script move -> stale solution clears cleanly
    const expectedSecond = sol.allMoves[1];
    const wrongMove = expectedSecond === 'M' ? "M'" : 'M';
    useCubeStore.getState().enqueueManualMove(wrongMove);
    drainAnimations();
    expect(useCubeStore.getState().solution).toBeNull();
    expect(useCubeStore.getState().solutionMoveCursor).toBe(0);
  });

  it('supports progressive Hint mode without revealing the full solution', async () => {
    const scrambled = applyMoves(createSolvedCube(), ['R', 'U', "F'", 'L']);
    useCubeStore.setState({ cubeState: scrambled, isSolved: false });

    await useCubeStore.getState().requestHint();
    const state = useCubeStore.getState();

    // Full solution remains hidden while hint is active
    expect(state.solution).toBeNull();
    expect(state.hint).not.toBeNull();
    expect(state.hint!.moveRevealed).toBe(false);
    expect(state.hint!.stage.length).toBeGreaterThan(0);
    expect(state.hint!.explanation.length).toBeGreaterThan(0);
    expect(state.hint!.remainingMoves).toBeGreaterThan(0);

    // Tier 2: Reveal just the single next move
    useCubeStore.getState().revealHintMove();
    expect(useCubeStore.getState().hint!.moveRevealed).toBe(true);

    // Execute just that one hinted move and confirm hint clears afterward
    const hintedMove = useCubeStore.getState().hint!.nextMove;
    useCubeStore.getState().executeHintMove();
    expect(useCubeStore.getState().activeMove?.notation).toBe(hintedMove);
    drainAnimations();

    expect(useCubeStore.getState().hint).toBeNull();
    expect(useCubeStore.getState().moveCount).toBe(1);
    expect(useCubeStore.getState().history).toEqual([hintedMove]);
  });

  it('maps view-relative moves according to current 360 camera orientation (including upside down)', () => {
    useCubeStore.getState().setCameraViewFaces({
      F: 'F',
      B: 'B',
      U: 'D',
      D: 'U',
      R: 'L',
      L: 'R',
    });

    useCubeStore.getState().enqueueViewRelativeMove('R');
    expect(useCubeStore.getState().activeMove?.notation).toBe('L');
    drainAnimations();

    useCubeStore.getState().enqueueViewRelativeMove('U');
    expect(useCubeStore.getState().activeMove?.notation).toBe('D');
    drainAnimations();
  });

  it('supports camera nudges, 180 flip, and keymap mode switching', () => {
    useCubeStore.getState().nudgeCamera(45, 0, 0);
    expect(useCubeStore.getState().cameraNudge?.yawDeg).toBe(45);

    useCubeStore.getState().flipCameraUpsideDown();
    expect(useCubeStore.getState().cameraNudge?.rollDeg).toBe(180);

    useCubeStore.getState().setKeymapMode('ergonomic');
    expect(useCubeStore.getState().keymapMode).toBe('ergonomic');
  });

  it('records every auto-played full-solve move into history, supports pause/resume, and replays cleanly', async () => {
    const scrambled = applyMoves(createSolvedCube(), ['R', 'U', "F'", 'D2']);
    useCubeStore.setState({
      cubeState: scrambled,
      isSolved: false,
      history: ['R', 'U', "F'", 'D2'],
      moveCount: 4,
    });

    await useCubeStore.getState().computeSolution();
    const sol = useCubeStore.getState().solution!;
    expect(sol.allMoves.length).toBeGreaterThan(2);

    // Change speed to 3x and start E2E playback
    useCubeStore.getState().setAnimationSpeed(3);
    useCubeStore.getState().toggleAutoPlay();
    expect(useCubeStore.getState().isAutoPlaying).toBe(true);

    // Advance 2 moves, then pause
    useCubeStore.getState().completeActiveMove();
    useCubeStore.getState().completeActiveMove();
    useCubeStore.getState().toggleAutoPlay(); // pause!
    expect(useCubeStore.getState().isAutoPlaying).toBe(false);

    // Let currently active 3rd move finish cleanly
    drainAnimations(5);
    const pausedCursor = useCubeStore.getState().solutionMoveCursor;
    expect(pausedCursor).toBe(3);
    expect(useCubeStore.getState().history).toEqual([
      'R',
      'U',
      "F'",
      'D2',
      ...sol.allMoves.slice(0, 3),
    ]);
    expect(useCubeStore.getState().moveCount).toBe(4 + 3);

    // Undo one move while paused -> keeps solution intact and decrements cursor!
    useCubeStore.getState().undo();
    drainAnimations(5);
    expect(useCubeStore.getState().solution).not.toBeNull();
    expect(useCubeStore.getState().solutionMoveCursor).toBe(2);
    expect(useCubeStore.getState().moveCount).toBe(4 + 2);

    // Resume playback to complete the full solve E2E
    useCubeStore.getState().toggleAutoPlay();
    drainAnimations(1000);

    expect(useCubeStore.getState().isSolved).toBe(true);
    expect(useCubeStore.getState().isAutoPlaying).toBe(false);
    expect(useCubeStore.getState().history).toEqual(['R', 'U', "F'", 'D2', ...sol.allMoves]);
    expect(useCubeStore.getState().moveCount).toBe(4 + sol.allMoves.length);

    // Replay E2E resets back to solution start state & pre-solve history and starts playing
    useCubeStore.getState().replaySolution();
    expect(useCubeStore.getState().isAutoPlaying).toBe(true);
    expect(useCubeStore.getState().solutionMoveCursor).toBe(0);
    expect(useCubeStore.getState().history).toEqual(['R', 'U', "F'", 'D2']);
    expect(useCubeStore.getState().moveCount).toBe(4);

    drainAnimations(1000);
    expect(useCubeStore.getState().isSolved).toBe(true);
    expect(useCubeStore.getState().history).toEqual(['R', 'U', "F'", 'D2', ...sol.allMoves]);
  });

  it('allows user to interrupt active playback with a manual move and continue on with intact history', async () => {
    const scrambled = applyMoves(createSolvedCube(), ['R', 'U', 'F']);
    useCubeStore.setState({
      cubeState: scrambled,
      isSolved: false,
      history: ['R', 'U', 'F'],
      moveCount: 3,
    });

    await useCubeStore.getState().computeSolution();
    const sol = useCubeStore.getState().solution!;

    // Start playing
    useCubeStore.getState().toggleAutoPlay();
    // Complete first move (second move is now active)
    useCubeStore.getState().completeActiveMove();
    expect(useCubeStore.getState().isAutoPlaying).toBe(true);

    // User interrupts mid-playback with a manual move
    const interruptMove = sol.allMoves[1] === 'M' ? "M'" : 'M';
    useCubeStore.getState().enqueueManualMove(interruptMove);

    expect(useCubeStore.getState().isAutoPlaying).toBe(false);
    expect(useCubeStore.getState().solution).toBeNull();

    drainAnimations(10);

    // History must contain initial moves + already-committed solver moves + the interrupting manual move
    expect(useCubeStore.getState().history).toEqual([
      'R',
      'U',
      'F',
      sol.allMoves[0],
      sol.allMoves[1],
      interruptMove,
    ]);
    expect(useCubeStore.getState().moveCount).toBe(6);
  });

  it('toggles cubeSkin, colorblindMode, and showNetMap cleanly', () => {
    useCubeStore.getState().setCubeSkin('stickerless');
    expect(useCubeStore.getState().cubeSkin).toBe('stickerless');

    useCubeStore.getState().toggleColorblindMode();
    expect(useCubeStore.getState().colorblindMode).toBe(true);

    useCubeStore.getState().toggleNetMap();
    expect(useCubeStore.getState().showNetMap).toBe(true);
  });

  it('runs practice drills and executes custom algorithms in both animate and step-guide modes', () => {
    useCubeStore.getState().startDrill('checkerboard');
    drainAnimations(50);
    expect(useCubeStore.getState().isSolved).toBe(false);
    expect(useCubeStore.getState().moveCount).toBe(0);

    // Animate an algorithm directly onto the cube (recorded in history)
    useCubeStore.getState().runAlgorithm(['R', 'U', "R'", "U'"], 'animate');
    drainAnimations(50);
    expect(useCubeStore.getState().history).toEqual(['R', 'U', "R'", "U'"]);
    expect(useCubeStore.getState().moveCount).toBe(4);

    // Load an algorithm into the interactive step-by-step guide
    useCubeStore.getState().runAlgorithm(['F', 'R', 'U'], 'step-guide', 'Test Alg');
    const sol = useCubeStore.getState().solution;
    expect(sol).not.toBeNull();
    expect(sol!.allMoves).toEqual(['F', 'R', 'U']);
    expect(useCubeStore.getState().solutionMoveCursor).toBe(0);
  });

  it('hydrates cube state, skin, and colorblind preference from a shareable URL hash', () => {
    const applied = useCubeStore
      .getState()
      .applyShareHash("#alg=R+U+R'+U'&skin=frosted&cb=1");
    expect(applied).toBe(true);
    expect(useCubeStore.getState().isSolved).toBe(false);
    expect(useCubeStore.getState().cubeSkin).toBe('frosted');
    expect(useCubeStore.getState().colorblindMode).toBe(true);

    expect(useCubeStore.getState().applyShareHash('#invalid=1')).toBe(false);
  });

  it('focusActiveGuidedMove sets a 3/4 camera target pose for the active guided move', () => {
    useCubeStore.getState().runAlgorithm(['B', "R'", 'U2'], 'step-guide', 'Test Focus');
    useCubeStore.getState().focusActiveGuidedMove();

    const target = useCubeStore.getState().cameraCustomTarget;
    expect(target).not.toBeNull();
    // Back face (-Z) focus pose must sit on the -Z side
    expect(target!.position[2]).toBeLessThan(-5);
  });

  it('supports configurable scrambleDepth (clamped 1..40) and scrambles cleanly from solved at exact depth', () => {
    // First scramble deep
    useCubeStore.getState().scramble(20);
    drainAnimations();

    // Configure depth 3 and scramble without explicit argument
    useCubeStore.getState().setScrambleDepth(3);
    expect(useCubeStore.getState().scrambleDepth).toBe(3);

    useCubeStore.getState().scramble();
    // 1 active move + 2 queued = exactly 3 moves
    expect(useCubeStore.getState().activeMove).not.toBeNull();
    expect(useCubeStore.getState().moveQueue).toHaveLength(2);
    // Reset to solved before applying the 3 scramble moves so depth is exact
    expect(isCubeSolved(useCubeStore.getState().cubeState)).toBe(true);

    drainAnimations();
    expect(useCubeStore.getState().isSolved).toBe(false);

    // Clamping guardrails
    useCubeStore.getState().setScrambleDepth(0);
    expect(useCubeStore.getState().scrambleDepth).toBe(1);
    useCubeStore.getState().setScrambleDepth(999);
    expect(useCubeStore.getState().scrambleDepth).toBe(40);
  });
});
