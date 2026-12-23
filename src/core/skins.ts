import { CubeSkinId, FACE_COLORS, StickerColor } from './types';

export interface CubeSkinSpec {
  id: CubeSkinId;
  name: string;
  description: string;
  bodyColor: string;
  bodyHighlightColor: string;
  bodyRoughness: number;
  bodyMetalness: number;
  bodyClearcoat: number;
  stickerSize: number;
  stickerRadius: number;
  cubieGap: number;
}

export const CUBE_SKINS: CubeSkinSpec[] = [
  {
    id: 'obsidian',
    name: 'Obsidian Stickered',
    description: 'Sculpted matte-black cubies with satin inset tiles',
    bodyColor: '#11141b',
    bodyHighlightColor: '#252e46',
    bodyRoughness: 0.28,
    bodyMetalness: 0.14,
    bodyClearcoat: 0.55,
    stickerSize: 0.78,
    stickerRadius: 0.12,
    cubieGap: 1.012,
  },
  {
    id: 'stickerless',
    name: 'Stickerless Pro',
    description: 'Flush full-bleed competition speedcube tiles with minimal seams',
    bodyColor: '#1a1e28',
    bodyHighlightColor: '#313c58',
    bodyRoughness: 0.34,
    bodyMetalness: 0.06,
    bodyClearcoat: 0.35,
    stickerSize: 0.9,
    stickerRadius: 0.14,
    cubieGap: 1.004,
  },
  {
    id: 'frosted',
    name: 'Frosted Ivory',
    description: 'Classic light matte-white speedcube plastic with crisp contrast',
    bodyColor: '#dce3ee',
    bodyHighlightColor: '#a5b4fc',
    bodyRoughness: 0.36,
    bodyMetalness: 0.04,
    bodyClearcoat: 0.4,
    stickerSize: 0.79,
    stickerRadius: 0.12,
    cubieGap: 1.012,
  },
];

export function getCubeSkin(id: CubeSkinId): CubeSkinSpec {
  return CUBE_SKINS.find((s) => s.id === id) ?? CUBE_SKINS[0];
}

/**
 * High-contrast Okabe-Ito-inspired colorblind-accessible palette
 * (separates Red/Green/Orange cleanly for deuteranopia, protanopia, and tritanopia).
 */
export const COLORBLIND_PALETTE: Record<
  StickerColor,
  { name: string; hex: string; tailwind: string }
> = {
  W: { name: 'White', hex: '#f8fafc', tailwind: 'bg-slate-50 text-slate-900' },
  Y: { name: 'Yellow', hex: '#f5e027', tailwind: 'bg-yellow-300 text-slate-950' },
  R: { name: 'Magenta-Red', hex: '#cc3377', tailwind: 'bg-pink-600 text-white' },
  O: { name: 'Amber-Orange', hex: '#ee7733', tailwind: 'bg-orange-500 text-white' },
  G: { name: 'Teal-Green', hex: '#009988', tailwind: 'bg-teal-600 text-white' },
  B: { name: 'Cobalt-Blue', hex: '#0077bb', tailwind: 'bg-sky-600 text-white' },
};

/**
 * Distinct geometric symbols rendered on tiles when Colorblind Assist is enabled,
 * ensuring 100% distinguishability even in pure grayscale.
 */
export const TILE_SYMBOLS: Record<
  StickerColor,
  { symbol: string; shape: 'circle' | 'triangle' | 'square' | 'diamond' | 'cross' | 'star'; inkHex: string }
> = {
  W: { symbol: '○', shape: 'circle', inkHex: '#1e293b' },
  Y: { symbol: '△', shape: 'triangle', inkHex: '#1e293b' },
  R: { symbol: '■', shape: 'square', inkHex: '#ffffff' },
  O: { symbol: '◆', shape: 'diamond', inkHex: '#1e293b' },
  G: { symbol: '✕', shape: 'cross', inkHex: '#ffffff' },
  B: { symbol: '★', shape: 'star', inkHex: '#ffffff' },
};

export function getActivePalette(colorblindMode: boolean) {
  return colorblindMode ? COLORBLIND_PALETTE : FACE_COLORS;
}
