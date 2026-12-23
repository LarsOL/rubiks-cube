import Cube from 'cubejs';
import { describe, expect, it } from 'vitest';
import {
  applyFaceletMove,
  applyFaceletMoveByIndex,
  applyMove,
  applyMoves,
  axisLayerTurnToMove,
  cloneCubeState,
  createSolvedCube,
  createSolvedFacelets,
  cubeStateToFacelets,
  expandDoubleMoves,
  faceletsToCubeState,
  generateScramble,
  getCenterColors,
  getStickerAt,
  hashFacelets,
  HTM_MOVES,
  invertMove,
  invertSequence,
  isCubeSolved,
  isFaceletsSolved,
  parseMove,
  parseMoveSequence,
  QTM_MOVES,
  simplifyMoves,
  SLICE_SPECS,
  toKociembaFaceletString,
} from './cubeEngine';
import { Axis, MoveNotation, SliceFace } from './types';

const ALL_SLICES: SliceFace[] = ['U', 'D', 'R', 'L', 'F', 'B', 'M', 'E', 'S'];

describe('cubeEngine', () => {
  describe('createSolvedCube & immutability', () => {
    it('creates 27 cubies with 54 total stickers in standard WCA orientation', () => {
      const cube = createSolvedCube();
      expect(cube.cubies).toHaveLength(27);

      const stickerCount = cube.cubies.reduce(
        (sum, cubie) => sum + Object.keys(cubie.stickers).length,
        0
      );
      expect(stickerCount).toBe(54);
      expect(isCubeSolved(cube)).toBe(true);

      expect(getCenterColors(cube)).toEqual({
        U: 'W',
        D: 'Y',
        R: 'R',
        L: 'O',
        F: 'G',
        B: 'B',
      });
    });

    it('cloneCubeState produces a deep independent copy', () => {
      const original = createSolvedCube();
      const copy = cloneCubeState(original);

      copy.cubies[0].position[0] = 99;
      copy.cubies[0].stickers.U = 'Y';

      expect(original.cubies[0].position[0]).not.toBe(99);
      expect(isCubeSolved(original)).toBe(true);
    });

    it('getStickerAt throws for non-existent cubie or interior face', () => {
      const cube = createSolvedCube();
      expect(() => getStickerAt(cube, [0, 0, 0], 'U')).toThrow();
      expect(() => getStickerAt(cube, [2, 0, 0], 'R')).toThrow();
    });
  });

  describe('parseMove & parseMoveSequence', () => {
    it('parses all 27 valid single, prime, and double notations', () => {
      for (const face of ALL_SLICES) {
        const cw = parseMove(face);
        expect(cw.face).toBe(face);
        expect(cw.clockwise).toBe(true);
        expect(cw.isDouble).toBe(false);

        const ccw = parseMove(`${face}'`);
        expect(ccw.face).toBe(face);
        expect(ccw.clockwise).toBe(false);
        expect(ccw.quarterTurns).toBe(cw.quarterTurns * -1);

        const dbl = parseMove(`${face}2`);
        expect(dbl.face).toBe(face);
        expect(dbl.isDouble).toBe(true);
        expect(dbl.quarterTurns).toBe(2);
      }
    });

    it('throws on invalid notations', () => {
      expect(() => parseMove('X')).toThrow();
      expect(() => parseMove('U3')).toThrow();
      expect(() => parseMove('u')).toThrow();
      expect(() => parseMove('')).toThrow();
    });

    it('parses whitespace-separated move sequences and handles empty strings', () => {
      expect(parseMoveSequence('')).toEqual([]);
      expect(parseMoveSequence('   ')).toEqual([]);
      expect(parseMoveSequence("  R   U'  F2  M' ")).toEqual(['R', "U'", 'F2', "M'"]);
    });
  });

  describe('group theory invariants across all 9 slices', () => {
    it.each(ALL_SLICES)('slice %s satisfies X^4 = I, X2^2 = I, X*X\' = I, and X2 = X*X', (slice) => {
      const solved = createSolvedCube();
      const cw = slice as MoveNotation;
      const ccw = `${slice}'` as MoveNotation;
      const dbl = `${slice}2` as MoveNotation;

      // Single turn breaks solved state
      expect(isCubeSolved(applyMove(solved, cw))).toBe(false);
      expect(isCubeSolved(applyMove(solved, ccw))).toBe(false);
      expect(isCubeSolved(applyMove(solved, dbl))).toBe(false);

      // X^4 = identity
      expect(isCubeSolved(applyMoves(solved, [cw, cw, cw, cw]))).toBe(true);
      expect(isCubeSolved(applyMoves(solved, [ccw, ccw, ccw, ccw]))).toBe(true);

      // X2^2 = identity
      expect(isCubeSolved(applyMoves(solved, [dbl, dbl]))).toBe(true);

      // X * X' = identity and X' * X = identity
      expect(isCubeSolved(applyMoves(solved, [cw, ccw]))).toBe(true);
      expect(isCubeSolved(applyMoves(solved, [ccw, cw]))).toBe(true);

      // X2 matches X followed by X sticker-for-sticker
      const viaDouble = applyMove(solved, dbl);
      const viaTwoSingles = applyMoves(solved, [cw, cw]);
      expect(toKociembaFaceletString(viaDouble)).toBe(toKociembaFaceletString(viaTwoSingles));
    });

    it('satisfies sexy move order-6 property: (R U R\' U\')^6 = I', () => {
      const solved = createSolvedCube();
      const sexy: MoveNotation[] = ['R', 'U', "R'", "U'"];
      let state = solved;
      for (let i = 1; i <= 6; i++) {
        state = applyMoves(state, sexy);
        expect(isCubeSolved(state)).toBe(i === 6);
      }
    });
  });

  describe('axisLayerTurnToMove (3D drag gesture mapping)', () => {
    it('maps every (axis, layer, direction) back to its exact Singmaster notation', () => {
      for (const face of ALL_SLICES) {
        const { axis, layer, cwQuarterTurn } = SLICE_SPECS[face];
        expect(axisLayerTurnToMove(axis, layer, cwQuarterTurn)).toBe(face);
        expect(axisLayerTurnToMove(axis, layer, (cwQuarterTurn * -1) as 1 | -1)).toBe(`${face}'`);
      }
    });

    it('throws for invalid axis/layer combinations', () => {
      expect(() => axisLayerTurnToMove('x' as Axis, 2 as unknown as 1, 1)).toThrow();
    });
  });

  describe('move sequence helpers', () => {
    it('inverts individual moves and full sequences correctly', () => {
      expect(invertMove('R')).toBe("R'");
      expect(invertMove("R'")).toBe('R');
      expect(invertMove('R2')).toBe('R2');
      expect(invertSequence(['R', "U'", 'F2', "M'"])).toEqual(['M', 'F2', 'U', "R'"]);
    });

    it('expands double moves into two quarter turns', () => {
      expect(expandDoubleMoves(['R2', "U'", 'F2', 'L'])).toEqual(['R', 'R', "U'", 'F', 'F', 'L']);
    });

    it('simplifies redundant consecutive same-face moves', () => {
      expect(simplifyMoves(['R', 'R'])).toEqual(['R2']);
      expect(simplifyMoves(['R', 'R', 'R'])).toEqual(["R'"]);
      expect(simplifyMoves(['R', 'R', 'R', 'R'])).toEqual([]);
      expect(simplifyMoves(['R', "R'"])).toEqual([]);
      expect(simplifyMoves(['R2', 'R2'])).toEqual([]);
      expect(simplifyMoves(['R2', 'R'])).toEqual(["R'"]);
      expect(simplifyMoves(['U', 'R', "R'", "U'"])).toEqual([]);
      expect(simplifyMoves(['F', 'R', 'R', "U'", 'U', 'F'])).toEqual(['F', 'R2', 'F']);
    });
  });

  describe('generateScramble', () => {
    it('generates requested length with no redundant consecutive faces or same-axis triples', () => {
      for (let run = 0; run < 20; run++) {
        const scramble = generateScramble(25);
        expect(scramble).toHaveLength(25);

        for (let i = 1; i < scramble.length; i++) {
          const prev = parseMove(scramble[i - 1]);
          const curr = parseMove(scramble[i]);
          expect(curr.face).not.toBe(prev.face);

          if (i >= 2) {
            const twoBack = parseMove(scramble[i - 2]);
            const allSameAxis = prev.axis === curr.axis && twoBack.axis === curr.axis;
            expect(allSameAxis).toBe(false);
          }
        }
      }
    });
  });

  describe('toKociembaFaceletString', () => {
    it('exports standard identity facelet string for a solved cube', () => {
      expect(toKociembaFaceletString(createSolvedCube())).toBe(
        'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB'
      );
    });

    it('matches cubejs across 30 random scrambles', () => {
      for (let i = 0; i < 30; i++) {
        const scramble = generateScramble(22);
        const ourCube = applyMoves(createSolvedCube(), scramble);
        const refCube = new Cube();
        refCube.move(scramble.join(' '));

        expect(toKociembaFaceletString(ourCube)).toBe(refCube.asString());
      }
    });

    it('remains valid relative to centers after middle slice turns', () => {
      // Rotating all 3 horizontal layers (U', E, D) is a whole-cube rotation -> still solved!
      const wholeCubeY = applyMoves(createSolvedCube(), ["U'", 'E', 'D']);
      expect(isCubeSolved(wholeCubeY)).toBe(true);
      expect(toKociembaFaceletString(wholeCubeY)).toBe(
        'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB'
      );
    });
  });

  describe('unified high-performance Uint8Array(54) facelet engine', () => {
    it('matches applyMove 1:1 across 50 random scrambles and round-trips to CubeState', () => {
      for (let run = 0; run < 50; run++) {
        const scramble = generateScramble(20);
        let state = createSolvedCube();
        let fast = createSolvedFacelets();

        for (const m of scramble) {
          state = applyMove(state, m);
          fast = applyFaceletMove(fast, m);
        }

        const expectedFast = cubeStateToFacelets(state);
        expect(Array.from(fast)).toEqual(Array.from(expectedFast));
        expect(isFaceletsSolved(fast)).toBe(isCubeSolved(state));

        const roundTrip = faceletsToCubeState(fast);
        expect(toKociembaFaceletString(roundTrip)).toBe(toKociembaFaceletString(state));
      }
    });

    it('supports QTM (12) and HTM (18) indexed moves and collision-free hashing', () => {
      const solved = createSolvedFacelets();
      expect(isFaceletsSolved(solved)).toBe(true);
      expect(QTM_MOVES).toHaveLength(12);
      expect(HTM_MOVES).toHaveLength(18);

      const dst = new Uint8Array(54);
      const afterR = applyFaceletMoveByIndex(solved, 2, 12, dst); // R
      expect(isFaceletsSolved(afterR)).toBe(false);
      expect(hashFacelets(afterR)).not.toBe(hashFacelets(solved));

      const restored = applyFaceletMoveByIndex(afterR, 3, 12); // R'
      expect(isFaceletsSolved(restored)).toBe(true);
      expect(hashFacelets(restored)).toBe(hashFacelets(solved));
    });
  });
});
