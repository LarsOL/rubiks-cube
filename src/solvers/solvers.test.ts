import { describe, expect, it } from 'vitest';
import {
  applyMoves,
  createSolvedCube,
  generateScramble,
  isCubeSolved,
  parseMoveSequence,
} from '../core/cubeEngine';
import { describeMove } from '../core/humanNotation';
import { beginnerSolver, cfopSolver, kociembaSolver, solverRegistry, SolverResult } from './index';

function assertValidSolutionMetadata(res: SolverResult) {
  expect(res.computeTimeMs).toBeGreaterThanOrEqual(0);
  expect(res.summary.length).toBeGreaterThan(0);

  const flattened = res.steps.flatMap((s) => s.moves);
  expect(flattened).toEqual(res.allMoves);

  const ids = new Set<string>();
  for (const step of res.steps) {
    expect(step.id.length).toBeGreaterThan(0);
    expect(ids.has(step.id)).toBe(false);
    ids.add(step.id);
    expect(step.stage.length).toBeGreaterThan(0);
    expect(step.title.length).toBeGreaterThan(0);
    expect(step.explanation.length).toBeGreaterThan(0);
    expect(step.moves.length).toBeGreaterThan(0);

    // Every emitted move must translate cleanly to a human instruction
    for (const move of step.moves) {
      const guide = describeMove(move);
      expect(guide.instruction.length).toBeGreaterThan(0);
    }
  }
}

describe('Pluggable Solvers', () => {
  it('registers Kociemba, CFOP, and Beginner solvers', () => {
    const ids = solverRegistry.list().map((s) => s.id);
    expect(ids).toContain('kociemba');
    expect(ids).toContain('cfop');
    expect(ids).toContain('beginner-lbl');
  });

  it('both solvers return empty solution immediately when cube is already solved', async () => {
    const solved = createSolvedCube();

    const lblRes = await beginnerSolver.solve(solved);
    expect(lblRes.allMoves).toEqual([]);
    expect(lblRes.steps).toEqual([]);
    assertValidSolutionMetadata(lblRes);

    const kocRes = await kociembaSolver.solve(solved);
    expect(kocRes.allMoves).toEqual([]);
    expect(kocRes.steps).toEqual([]);
    assertValidSolutionMetadata(kocRes);

    const cfopRes = await cfopSolver.solve(solved);
    expect(cfopRes.allMoves).toEqual([]);
    expect(cfopRes.steps).toEqual([]);
    assertValidSolutionMetadata(cfopRes);
  }, 30000);

  it('CFOP Speedsolve solves 30 random scrambles, superflip, and middle-slice scrambles with fewer moves than Beginner', async () => {
    let cfopTotal = 0;
    let lblTotal = 0;

    for (let i = 0; i < 30; i++) {
      const scramble = generateScramble(25);
      const scrambled = applyMoves(createSolvedCube(), scramble);
      const res = await cfopSolver.solve(scrambled);

      expect(isCubeSolved(applyMoves(scrambled, res.allMoves))).toBe(true);
      assertValidSolutionMetadata(res);
      cfopTotal += res.allMoves.length;

      if (i < 10) {
        const lbl = await beginnerSolver.solve(scrambled);
        lblTotal += lbl.allMoves.length;
      }
    }

    // CFOP average move count should be meaningfully shorter than Beginner LBL
    expect(cfopTotal / 30).toBeLessThan(lblTotal / 10);

    // Superflip
    const superflip = parseMoveSequence("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2");
    const sfState = applyMoves(createSolvedCube(), superflip);
    const sfRes = await cfopSolver.solve(sfState);
    expect(isCubeSolved(applyMoves(sfState, sfRes.allMoves))).toBe(true);
    assertValidSolutionMetadata(sfRes);

    // Middle-slice scramble
    const midScramble = parseMoveSequence("M U R' E F2 S' L D2 M'");
    const midState = applyMoves(createSolvedCube(), midScramble);
    const midRes = await cfopSolver.solve(midState);
    expect(isCubeSolved(applyMoves(midState, midRes.allMoves))).toBe(true);
    assertValidSolutionMetadata(midRes);
  });

  it('Beginner Layer-by-Layer solves 30 random scrambles, superflip, 1-move, and middle-slice scrambles', async () => {
    // 1-move scramble
    const oneMove = applyMoves(createSolvedCube(), ['R']);
    const oneMoveRes = await beginnerSolver.solve(oneMove);
    expect(isCubeSolved(applyMoves(oneMove, oneMoveRes.allMoves))).toBe(true);
    assertValidSolutionMetadata(oneMoveRes);

    // 30 random scrambles
    for (let i = 0; i < 30; i++) {
      const scramble = generateScramble(25);
      const scrambled = applyMoves(createSolvedCube(), scramble);
      const res = await beginnerSolver.solve(scrambled);

      expect(isCubeSolved(applyMoves(scrambled, res.allMoves))).toBe(true);
      assertValidSolutionMetadata(res);
    }

    // Superflip (all 12 edges flipped in place)
    const superflip = parseMoveSequence("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2");
    const sfState = applyMoves(createSolvedCube(), superflip);
    const sfRes = await beginnerSolver.solve(sfState);
    expect(isCubeSolved(applyMoves(sfState, sfRes.allMoves))).toBe(true);
    assertValidSolutionMetadata(sfRes);

    // Scramble including middle slices (shifted centers)
    const midScramble = parseMoveSequence("M U R' E F2 S' L D2 M'");
    const midState = applyMoves(createSolvedCube(), midScramble);
    const midRes = await beginnerSolver.solve(midState);
    expect(isCubeSolved(applyMoves(midState, midRes.allMoves))).toBe(true);
    assertValidSolutionMetadata(midRes);
  });

  it('Kociemba Two-Phase solves 10 random scrambles + middle-slice scrambles in <= 25 moves', async () => {
    for (let i = 0; i < 10; i++) {
      const scramble = generateScramble(22);
      const scrambled = applyMoves(createSolvedCube(), scramble);
      const res = await kociembaSolver.solve(scrambled);

      expect(isCubeSolved(applyMoves(scrambled, res.allMoves))).toBe(true);
      expect(res.allMoves.length).toBeLessThanOrEqual(25);
      assertValidSolutionMetadata(res);
    }

    const midScramble = parseMoveSequence("M U R' E F2 S' L D2");
    const midState = applyMoves(createSolvedCube(), midScramble);
    const midRes = await kociembaSolver.solve(midState);
    expect(isCubeSolved(applyMoves(midState, midRes.allMoves))).toBe(true);
    assertValidSolutionMetadata(midRes);
  }, 30000);
});
