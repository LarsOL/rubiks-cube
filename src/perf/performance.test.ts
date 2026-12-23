import { beforeAll, describe, expect, it } from 'vitest';
import {
  applyFaceletMoveByIndex,
  applyMove,
  applyMoves,
  createSolvedCube,
  createSolvedFacelets,
  FaceletArray,
  generateScramble,
  isCubeSolved,
} from '../core/cubeEngine';
import { DrillId, generateDrillMoves } from '../core/drills';
import { buildShareHash, parseShareHash } from '../core/shareUrl';
import { MoveNotation } from '../core/types';
import { getViewRelativeFaces, mapViewMoveToWorld } from '../core/viewMapping';
import { encodeFacelets, getFeatureDimension } from '../ml/features';
import { beginnerSolver, cfopSolver, kociembaSolver } from '../solvers';
import { useCubeStore } from '../store/useCubeStore';
import { COMPUTE_BUDGETS_MS } from './benchmarkBudget';

function drainStoreAnimations(maxSteps = 1000) {
  let steps = 0;
  while (useCubeStore.getState().activeMove !== null && steps < maxSteps) {
    useCubeStore.getState().completeActiveMove();
    steps++;
  }
}

describe('Happy-Path Performance Regression Suite', () => {
  // Pre-generate deterministic batch of 20 scrambled states for solver benchmarks
  const scrambledCubes = Array.from({ length: 20 }, () =>
    applyMoves(createSolvedCube(), generateScramble(20))
  );

  beforeAll(async () => {
    // Warm up Kociemba pruning tables once before timing solve latency
    if (kociembaSolver.warmup) {
      await kociembaSolver.warmup();
    }
  }, 30000);

  it(`cube engine executes 10,000 moves within ${COMPUTE_BUDGETS_MS.moves10k}ms`, () => {
    const pattern: MoveNotation[] = ['R', 'U', "R'", "U'", 'F2', 'L', "D'", 'M', 'E', 'S'];
    let state = createSolvedCube();

    const start = performance.now();
    for (let i = 0; i < 10_000; i++) {
      state = applyMove(state, pattern[i % pattern.length]);
    }
    const elapsed = performance.now() - start;

    expect(state.cubies).toHaveLength(27);
    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.moves10k);
  });

  it(`unified fast Uint8Array(54) facelet engine executes 200,000 moves within ${COMPUTE_BUDGETS_MS.faceletMoves200k}ms`, () => {
    let cur: FaceletArray = createSolvedFacelets();
    let dst: FaceletArray = new Uint8Array(54);

    const start = performance.now();
    for (let i = 0; i < 200_000; i++) {
      applyFaceletMoveByIndex(cur, i % 12, 12, dst);
      const tmp = cur;
      cur = dst;
      dst = tmp;
    }
    const elapsed = performance.now() - start;

    expect(cur).toHaveLength(54);
    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.faceletMoves200k);
  });

  it(`ML hybrid feature encoder encodes 10,000 states within ${COMPUTE_BUDGETS_MS.mlFeatureEncode10k}ms`, () => {
    const facelets = createSolvedFacelets();
    const out = new Float32Array(getFeatureDimension('hybrid'));

    const start = performance.now();
    for (let i = 0; i < 10_000; i++) {
      encodeFacelets(facelets, 'hybrid', out);
    }
    const elapsed = performance.now() - start;

    expect(out[0]).toBe(1);
    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.mlFeatureEncode10k);
  });

  it(`shareable URL hash & facelet round-trip runs 1,000x within ${COMPUTE_BUDGETS_MS.faceletAndShare1k}ms`, () => {
    const sample = scrambledCubes[0];
    const start = performance.now();
    for (let i = 0; i < 1000; i++) {
      const hash = buildShareHash({ state: sample, skin: 'stickerless', colorblind: true });
      const parsed = parseShareHash(hash);
      if (!parsed?.cubeState) throw new Error('Share URL parse failed');
    }
    const elapsed = performance.now() - start;

    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.faceletAndShare1k);
  });

  it(`360° camera view-relative mapping runs 10,000x within ${COMPUTE_BUDGETS_MS.viewMapping10k}ms`, () => {
    const poses: [[number, number, number], [number, number, number]][] = [
      [[6.6, 5.2, 7.0], [0, 1, 0]],
      [[0, 0, -9.5], [0, 1, 0]],
      [[0, 0, 9.5], [0, -1, 0]],
      [[-6.6, -4.4, -7.0], [0.2, -0.9, 0.3]],
    ];
    const moves: MoveNotation[] = ['R', "U'", 'F2', 'M', 'E', 'S'];

    const start = performance.now();
    for (let i = 0; i < 10_000; i++) {
      const [pos, up] = poses[i % poses.length];
      const map = getViewRelativeFaces(pos, up);
      mapViewMoveToWorld(moves[i % moves.length], map);
    }
    const elapsed = performance.now() - start;

    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.viewMapping10k);
  });

  it(`Beginner Layer-by-Layer solves 20 scrambles within ${COMPUTE_BUDGETS_MS.beginner20Solves}ms`, async () => {
    const start = performance.now();
    for (const cube of scrambledCubes) {
      const res = await beginnerSolver.solve(cube);
      expect(isCubeSolved(applyMoves(cube, res.allMoves))).toBe(true);
    }
    const elapsed = performance.now() - start;

    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.beginner20Solves);
  });

  it(`CFOP Speedsolve (2-Look) solves 20 scrambles within ${COMPUTE_BUDGETS_MS.cfop20Solves}ms`, async () => {
    const start = performance.now();
    for (const cube of scrambledCubes) {
      const res = await cfopSolver.solve(cube);
      expect(isCubeSolved(applyMoves(cube, res.allMoves))).toBe(true);
    }
    const elapsed = performance.now() - start;

    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.cfop20Solves);
  });

  it(`Kociemba Two-Phase solves 10 scrambles (post-warmup) within ${COMPUTE_BUDGETS_MS.kociemba10SolvesPostWarmup}ms`, async () => {
    const start = performance.now();
    for (let i = 0; i < 10; i++) {
      const cube = scrambledCubes[i];
      const res = await kociembaSolver.solve(cube);
      expect(isCubeSolved(applyMoves(cube, res.allMoves))).toBe(true);
    }
    const elapsed = performance.now() - start;

    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.kociemba10SolvesPostWarmup);
  }, 30000);

  it(`Practice drill generator produces 50 stage drills within ${COMPUTE_BUDGETS_MS.drills50Generations}ms`, () => {
    const drills: DrillId[] = ['last-layer', 'pll-only', 'middle-layer'];
    const start = performance.now();
    for (let i = 0; i < 50; i++) {
      const moves = generateDrillMoves(drills[i % drills.length]);
      expect(moves.length).toBeGreaterThan(0);
    }
    const elapsed = performance.now() - start;

    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.drills50Generations);
  });

  it(`Store E2E happy paths (Scramble → Hint → CFOP Full Solve → Play/Pause/Undo/Replay → 100 manual moves + Undo/Redo) stay within ${COMPUTE_BUDGETS_MS.storeE2eHappyPaths}ms`, async () => {
    useCubeStore.getState().resetCube();
    useCubeStore.setState({ soundEnabled: false, selectedSolverId: 'cfop', animationSpeed: 3 });

    const start = performance.now();

    // 1. Scramble -> Progressive Hint -> Reveal -> Execute Hint
    useCubeStore.getState().scramble(20);
    drainStoreAnimations();
    await useCubeStore.getState().requestHint();
    useCubeStore.getState().revealHintMove();
    useCubeStore.getState().executeHintMove();
    drainStoreAnimations();

    // 2. CFOP Full Solve -> Play E2E -> Pause -> Undo -> Resume -> Replay E2E
    await useCubeStore.getState().computeSolution();
    useCubeStore.getState().toggleAutoPlay();
    useCubeStore.getState().completeActiveMove();
    useCubeStore.getState().completeActiveMove();
    useCubeStore.getState().toggleAutoPlay(); // pause
    drainStoreAnimations(10);
    useCubeStore.getState().undo();
    drainStoreAnimations(10);
    useCubeStore.getState().toggleAutoPlay(); // resume to solved
    drainStoreAnimations(1000);
    expect(useCubeStore.getState().isSolved).toBe(true);

    useCubeStore.getState().replaySolution();
    drainStoreAnimations(1000);
    expect(useCubeStore.getState().isSolved).toBe(true);

    // 3. 100 manual moves + 50 undos + 50 redos
    const manualSeq: MoveNotation[] = ['R', 'U', "R'", "U'"];
    for (let i = 0; i < 100; i++) {
      useCubeStore.getState().enqueueManualMove(manualSeq[i % manualSeq.length]);
    }
    drainStoreAnimations(200);
    for (let i = 0; i < 50; i++) {
      useCubeStore.getState().undo();
      drainStoreAnimations(5);
    }
    for (let i = 0; i < 50; i++) {
      useCubeStore.getState().redo();
      drainStoreAnimations(5);
    }

    const elapsed = performance.now() - start;
    expect(elapsed).toBeLessThan(COMPUTE_BUDGETS_MS.storeE2eHappyPaths);
  });
});
