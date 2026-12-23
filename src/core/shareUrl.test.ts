import { describe, expect, it } from 'vitest';
import {
  applyMoves,
  createSolvedCube,
  generateScramble,
  isCubeSolved,
  toKociembaFaceletString,
} from './cubeEngine';
import { buildShareHash, parseShareHash } from './shareUrl';

describe('shareUrl (stateless shareable URL hash encoding)', () => {
  it('round-trips arbitrary scrambled cube states via #state=... cleanly', () => {
    for (let i = 0; i < 15; i++) {
      const scramble = generateScramble(20);
      const scrambled = applyMoves(createSolvedCube(), scramble);
      const hash = buildShareHash({ state: scrambled, skin: 'stickerless', colorblind: true });

      expect(hash.startsWith('#')).toBe(true);
      const parsed = parseShareHash(hash);

      expect(parsed).not.toBeNull();
      expect(parsed!.cubeState).toBeDefined();
      expect(toKociembaFaceletString(parsed!.cubeState!)).toBe(
        toKociembaFaceletString(scrambled)
      );
      expect(parsed!.skin).toBe('stickerless');
      expect(parsed!.colorblind).toBe(true);
    }
  });

  it('encodes and decodes algorithm share links via #alg=...', () => {
    const hash = buildShareHash({ alg: ['R', 'U', "R'", "U'", 'F2'] });
    const parsed = parseShareHash(hash);

    expect(parsed).not.toBeNull();
    expect(parsed!.alg).toEqual(['R', 'U', "R'", "U'", 'F2']);
    expect(parsed!.cubeState).toBeDefined();
    expect(isCubeSolved(parsed!.cubeState!)).toBe(false);
  });

  it('returns null safely for empty, invalid, or tampered hashes', () => {
    expect(parseShareHash('')).toBeNull();
    expect(parseShareHash('#')).toBeNull();
    expect(parseShareHash('#state=INVALID')).toBeNull();
    expect(parseShareHash('#state=' + 'U'.repeat(54))).toBeNull(); // invalid sticker counts
    expect(parseShareHash('#alg=INVALID_MOVE')).toBeNull();
  });
});
