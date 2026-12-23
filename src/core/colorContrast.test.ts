import { describe, expect, it } from 'vitest';
import { FACE_COLORS, StickerColor } from './types';

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** Weighted RGB perceptual distance (Redmean approximation) */
function perceptualDistance(hexA: string, hexB: string): number {
  const [r1, g1, b1] = hexToRgb(hexA);
  const [r2, g2, b2] = hexToRgb(hexB);
  const rMean = (r1 + r2) / 2;
  const dr = r1 - r2;
  const dg = g1 - g2;
  const db = b1 - b2;
  return Math.sqrt(
    (2 + rMean / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rMean) / 256) * db * db
  );
}

describe('FACE_COLORS clarity & contrast', () => {
  const keys = Object.keys(FACE_COLORS) as StickerColor[];
  const bodyHex = '#11141b';

  it('maintains strong perceptual separation between every pair of sticker colors', () => {
    for (let i = 0; i < keys.length; i++) {
      for (let j = i + 1; j < keys.length; j++) {
        const a = FACE_COLORS[keys[i]].hex;
        const b = FACE_COLORS[keys[j]].hex;
        const dist = perceptualDistance(a, b);
        // Ensure even tricky pairs (Red/Orange, White/Yellow) stay well separated
        expect(dist, `${keys[i]} (${a}) vs ${keys[j]} (${b})`).toBeGreaterThan(175);
      }
    }
  });

  it('ensures every sticker color has clear luminance contrast against the dark cubie body', () => {
    const bodyLum = relativeLuminance(bodyHex);
    for (const key of keys) {
      const lum = relativeLuminance(FACE_COLORS[key].hex);
      const contrastRatio = (lum + 0.05) / (bodyLum + 0.05);
      expect(contrastRatio, `${key} contrast against body`).toBeGreaterThan(3.5);
    }
  });
});
