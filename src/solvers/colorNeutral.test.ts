import { describe, expect, it } from 'vitest';
import {
  applyMove,
  applyMoves,
  createSolvedCube,
  isCubeSolved,
  toKociembaFaceletString,
} from '../core/cubeEngine';
import { Face, MoveNotation } from '../core/types';
import { beginnerSolver } from './beginnerSolver';
import { cfopSolver } from './cfopSolver';
import {
  ALL_BASE_FACES,
  conjugateCubeToBase,
  selectBestBaseFace,
  unconjugateMoveFromBase,
} from './colorNeutral';

const OUTER_MOVES: MoveNotation[] = [
  'U', "U'", 'U2',
  'D', "D'", 'D2',
  'R', "R'", 'R2',
  'L', "L'", 'L2',
  'F', "F'", 'F2',
  'B', "B'", 'B2',
];

/**
 * Scrambles everything EXCEPT the Green (F) cross (keeps all 4 Green cross edges
 * solved in place with side centers aligned) by executing moves on B, R, L, U, D
 * conjugates that preserve the F cross — or directly using F-cross-preserving algs!
 */
function createSolvedGreenCrossScramble(): ReturnType<typeof createSolvedCube> {
  // Perform classic non-F-cross-breaking moves: conjugate standard corner/middle/last-layer
  // moves into F-bottom frame so the Green cross on F stays 100% solved while corners + B layer are scrambled!
  const virtualScramble: MoveNotation[] = [
    // Scramble U corners/edges and middle-layer edges while preserving D cross (which is world F!)
    'R', 'U', "R'", 'U', 'R', 'U2', "R'", // Sune (scrambles U, keeps D cross)
    'U',
    'L', "U'", "L'", "U'", "F'", 'U', 'F', // Middle-layer insert (keeps D cross)
    'U2',
    'R', 'U', "R'", "U'", 'R', 'U', "R'", // Pulls out a D corner, keeps D cross
    'B', 'U', "B'", 'U', 'B', 'U2', "B'", // Scrambles another U/D corner
  ];
  const worldMoves = virtualScramble.map((m) => unconjugateMoveFromBase(m, 'F'));
  return applyMoves(createSolvedCube(), worldMoves);
}

describe('Color-Neutral 6-Face Conjugation & Solvers', () => {
  it('satisfies exact group-conjugation parity for all 6 base faces and all 18 outer moves', () => {
    const sample = applyMoves(createSolvedCube(), ['R', 'U', "F'", 'L2', 'D', "B'"]);

    for (const baseFace of ALL_BASE_FACES) {
      const conjugated = conjugateCubeToBase(sample, baseFace);
      expect(conjugated.cubies).toHaveLength(27);

      for (const virtualMove of OUTER_MOVES) {
        const worldMove = unconjugateMoveFromBase(virtualMove, baseFace);
        const lhs = conjugateCubeToBase(applyMove(sample, worldMove), baseFace);
        const rhs = applyMove(conjugated, virtualMove);
        expect(toKociembaFaceletString(lhs)).toBe(toKociembaFaceletString(rhs));
      }
    }
  });

  it('detects a completed Green cross on F (and White cross on U) as the best base face', () => {
    const greenCrossCube = createSolvedGreenCrossScramble();
    expect(isCubeSolved(greenCrossCube)).toBe(false);
    expect(selectBestBaseFace(greenCrossCube)).toBe('F');

    // Even if offset by 1 F turn, F should still be detected as the best base face!
    const offsetGreenCross = applyMove(greenCrossCube, 'F');
    expect(selectBestBaseFace(offsetGreenCross)).toBe('F');

    // Completed White cross on U (rotate the same pattern to U)
    const whiteVirtual: MoveNotation[] = [
      'R', 'U', "R'", 'U', 'R', 'U2', "R'",
      'U',
      'L', "U'", "L'", "U'", "F'", 'U', 'F',
      'R', 'U', "R'", "U'",
    ];
    const whiteCrossMoves = whiteVirtual.map((m) => unconjugateMoveFromBase(m, 'U'));
    const whiteCrossCube = applyMoves(createSolvedCube(), whiteCrossMoves);
    expect(selectBestBaseFace(whiteCrossCube)).toBe('U');
  });

  it('Beginner LBL continues from an existing Green cross instead of asking for a Yellow cross', async () => {
    const cube = createSolvedGreenCrossScramble();
    const res = await beginnerSolver.solve(cube);

    expect(res.allMoves.length).toBeGreaterThan(0);
    expect(isCubeSolved(applyMoves(cube, res.allMoves))).toBe(true);

    // Must NOT tell the user to solve a Yellow cross!
    expect(res.steps[0].stage).not.toContain('Yellow');
    // Since Green cross is already done, Stage 1 is skipped and it starts with Green Corners (or later)
    expect(res.steps.some((s) => s.stage.includes('Yellow Cross'))).toBe(false);
    expect(res.steps[0].stage).toContain('Green');
  });

  it('CFOP continues from an existing Green cross instead of asking for a Yellow cross', async () => {
    const cube = createSolvedGreenCrossScramble();
    const res = await cfopSolver.solve(cube);

    expect(res.allMoves.length).toBeGreaterThan(0);
    expect(isCubeSolved(applyMoves(cube, res.allMoves))).toBe(true);

    expect(res.steps.some((s) => s.stage.includes('Yellow Cross'))).toBe(false);
    expect(res.steps[0].stage).toContain('F2L');
  });

  it('solves cleanly from any of the 6 faces as a pre-built cross base in both Beginner and CFOP', async () => {
    const virtualScramble: MoveNotation[] = [
      'R', 'U', "R'", 'U', 'R', 'U2', "R'",
      'L', "U'", "L'", "U'", "F'", 'U', 'F',
      'U', 'R', 'U', "R'", "U'",
    ];

    for (const face of ALL_BASE_FACES as readonly Face[]) {
      const worldMoves = virtualScramble.map((m) => unconjugateMoveFromBase(m, face));
      const cube = applyMoves(createSolvedCube(), worldMoves);
      expect(selectBestBaseFace(cube)).toBe(face);

      const beg = await beginnerSolver.solve(cube);
      expect(isCubeSolved(applyMoves(cube, beg.allMoves))).toBe(true);

      const cfop = await cfopSolver.solve(cube);
      expect(isCubeSolved(applyMoves(cube, cfop.allMoves))).toBe(true);
    }
  });
});
