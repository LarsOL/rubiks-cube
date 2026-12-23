export type Face = 'U' | 'D' | 'R' | 'L' | 'F' | 'B';
export type SliceFace = Face | 'M' | 'E' | 'S';
export type Axis = 'x' | 'y' | 'z';

/** Standard sticker color identifiers */
export type StickerColor = 'W' | 'Y' | 'R' | 'O' | 'G' | 'B';

/**
 * Singmaster move notation supporting outer faces (U, D, R, L, F, B)
 * and middle slices (M, E, S), with clockwise (""), counter-clockwise ("'"),
 * and 180-degree ("2") modifiers.
 */
export type MoveModifier = '' | "'" | '2';
export type MoveNotation = `${SliceFace}${MoveModifier}`;

export interface ParsedMove {
  notation: MoveNotation;
  face: SliceFace;
  axis: Axis;
  layer: -1 | 0 | 1;
  /** Signed number of 90-degree turns around the positive Three.js axis (+1 = +90deg, -1 = -90deg, 2 = 180deg) */
  quarterTurns: -1 | 1 | 2;
  /** Direction when looking directly at the face (or following slice convention) */
  clockwise: boolean;
  isDouble: boolean;
}

export type FaceColors = Partial<Record<Face, StickerColor>>;

export interface Cubie {
  /** Stable unique ID based on the cubie's solved home position, e.g. "1,-1,0" */
  id: string;
  /** Current grid coordinates in {-1, 0, 1}^3 */
  position: [number, number, number];
  /** Sticker colors currently facing each world face direction */
  stickers: FaceColors;
}

export interface CubeState {
  cubies: Cubie[];
}

export type KeymapMode = 'beginner' | 'ergonomic';
export type CubeSkinId = 'obsidian' | 'stickerless' | 'frosted';

export type CameraPresetId =
  | 'iso'
  | 'front'
  | 'back'
  | 'top'
  | 'bottom'
  | 'left'
  | 'right'
  | 'iso-back'
  | 'upside-down';

export interface CameraPreset {
  id: CameraPresetId;
  label: string;
  shortLabel: string;
  position: [number, number, number];
  /** Camera up vector (needed for top/bottom views so orbit stays well-behaved) */
  up?: [number, number, number];
}

export const FACE_COLORS: Record<StickerColor, { name: string; hex: string; tailwind: string }> = {
  W: { name: 'White', hex: '#f8fafc', tailwind: 'bg-slate-50 text-slate-900' },
  Y: { name: 'Yellow', hex: '#ffd500', tailwind: 'bg-yellow-400 text-slate-950' },
  R: { name: 'Red', hex: '#d91424', tailwind: 'bg-red-600 text-white' },
  O: { name: 'Orange', hex: '#ff7a00', tailwind: 'bg-orange-500 text-white' },
  G: { name: 'Green', hex: '#00b853', tailwind: 'bg-green-600 text-white' },
  B: { name: 'Blue', hex: '#1463f3', tailwind: 'bg-blue-600 text-white' },
};

export const SOLVED_FACE_COLOR: Record<Face, StickerColor> = {
  U: 'W',
  D: 'Y',
  R: 'R',
  L: 'O',
  F: 'G',
  B: 'B',
};
