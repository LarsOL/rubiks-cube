import { describe, expect, it } from 'vitest';
import {
  applyMoves,
  createSolvedCube,
  getCenterColors,
  getStickerAt,
  isCubeSolved,
} from './cubeEngine';
import {
  ALGORITHM_PRESETS,
  DRILL_PRESETS,
  generateDrillMoves,
  parseAlgorithmInput,
} from './drills';

describe('drills & algorithm runner', () => {
  it('generates Last-Layer-Only drills that preserve the entire first two layers (D + Middle)', () => {
    for (let i = 0; i < 10; i++) {
      const moves = generateDrillMoves('last-layer');
      const state = applyMoves(createSolvedCube(), moves);
      expect(isCubeSolved(state)).toBe(false);

      const centers = getCenterColors(state);
      // Every cubie in y = -1 (bottom) and y = 0 (middle) must remain completely solved!
      for (const cubie of state.cubies) {
        if (cubie.position[1] <= 0) {
          for (const [face, color] of Object.entries(cubie.stickers)) {
            expect(color).toBe(centers[face as keyof typeof centers]);
          }
        }
      }
    }
  });

  it('generates PLL-Only drills that also keep the entire Top (U) face oriented', () => {
    for (let i = 0; i < 8; i++) {
      const moves = generateDrillMoves('pll-only');
      const state = applyMoves(createSolvedCube(), moves);
      expect(isCubeSolved(state)).toBe(false);

      const centers = getCenterColors(state);
      // All 9 U stickers must match U center!
      for (const x of [-1, 0, 1]) {
        for (const z of [-1, 0, 1]) {
          expect(getStickerAt(state, [x, 1, z], 'U')).toBe(centers.U);
        }
      }
    }
  });

  it('generates Middle-Layer-Only drills that preserve the entire Bottom (D) layer', () => {
    for (let i = 0; i < 8; i++) {
      const moves = generateDrillMoves('middle-layer');
      const state = applyMoves(createSolvedCube(), moves);
      expect(isCubeSolved(state)).toBe(false);

      const centers = getCenterColors(state);
      for (const cubie of state.cubies) {
        if (cubie.position[1] === -1) {
          for (const [face, color] of Object.entries(cubie.stickers)) {
            expect(color).toBe(centers[face as keyof typeof centers]);
          }
        }
      }
    }
  });

  it('provides valid non-empty drill presets and famous algorithm presets', () => {
    expect(DRILL_PRESETS.length).toBeGreaterThanOrEqual(4);
    expect(ALGORITHM_PRESETS.length).toBeGreaterThanOrEqual(6);

    for (const preset of ALGORITHM_PRESETS) {
      const parsed = parseAlgorithmInput(preset.notation);
      expect(parsed.ok).toBe(true);
      if (parsed.ok) {
        expect(parsed.moves.length).toBeGreaterThan(0);
      }
    }
  });

  it('parses flexible algorithm strings (including unicode primes and parentheses) and rejects invalid tokens', () => {
    const ok = parseAlgorithmInput("(R U R' U') F2 R′");
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.moves).toEqual(['R', 'U', "R'", "U'", 'F2', "R'"]);
    }

    const bad = parseAlgorithmInput('R U Z9');
    expect(bad.ok).toBe(false);
  });
});
