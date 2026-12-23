import { describe, expect, it } from 'vitest';
import { StickerColor } from './types';
import {
  COLORBLIND_PALETTE,
  CUBE_SKINS,
  getActivePalette,
  TILE_SYMBOLS,
} from './skins';

const ALL_COLORS: StickerColor[] = ['W', 'Y', 'R', 'O', 'G', 'B'];

describe('skins & colorblind accessibility', () => {
  it('defines obsidian, stickerless, and frosted skins with valid geometry/material specs', () => {
    const ids = CUBE_SKINS.map((s) => s.id);
    expect(ids).toEqual(['obsidian', 'stickerless', 'frosted']);
    for (const skin of CUBE_SKINS) {
      expect(skin.stickerSize).toBeGreaterThan(0.7);
      expect(skin.stickerSize).toBeLessThanOrEqual(0.92);
    }
  });

  it('provides unique geometric tile symbols for all 6 colors in colorblind mode', () => {
    const symbols = ALL_COLORS.map((c) => TILE_SYMBOLS[c].symbol);
    expect(new Set(symbols).size).toBe(6);

    for (const c of ALL_COLORS) {
      expect(COLORBLIND_PALETTE[c].hex).toMatch(/^#[0-9a-f]{6}$/i);
      expect(TILE_SYMBOLS[c].inkHex).toMatch(/^#[0-9a-f]{6}$/i);
    }
  });

  it('switches active palette cleanly based on colorblind flag', () => {
    const standard = getActivePalette(false);
    const accessible = getActivePalette(true);
    expect(standard.R.hex).not.toBe(accessible.R.hex);
    expect(accessible.G.hex).toBe(COLORBLIND_PALETTE.G.hex);
  });
});
