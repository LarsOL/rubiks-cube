import { FaceletArray } from '../core/cubeEngine';
import { FeatureEncoding } from './types';

// Kociemba 54-facelet layout:
// U: 0..8   (center 4)
// R: 9..17  (center 13)
// F: 18..26 (center 22)
// D: 27..35 (center 31)
// L: 36..44 (center 40)
// B: 45..53 (center 49)

const NON_CENTER_INDICES: readonly number[] = (() => {
  const out: number[] = [];
  for (let i = 0; i < 54; i++) {
    if (i % 9 !== 4) out.push(i);
  }
  return out;
})();

/** The 8 corner cubies as triples of facelet indices [face0, face1, face2] */
const CORNER_FACELETS: readonly [number, number, number][] = [
  [8, 9, 20], // UFR
  [6, 18, 38], // UFL
  [0, 36, 47], // ULB
  [2, 45, 11], // URB
  [29, 26, 15], // DFR
  [27, 44, 24], // DFL
  [33, 53, 42], // DLB
  [35, 17, 51], // DRB
];

const CORNER_NAMES = ['UFR', 'UFL', 'ULB', 'URB', 'DFR', 'DFL', 'DLB', 'DRB'] as const;

/** The 12 edge cubies as pairs of facelet indices */
const EDGE_FACELETS: readonly [number, number][] = [
  [7, 19], // UF
  [5, 10], // UR
  [1, 46], // UB
  [3, 37], // UL
  [23, 12], // FR
  [14, 48], // RB
  [50, 39], // BL
  [41, 21], // LF
  [28, 25], // DF
  [32, 16], // DR
  [34, 52], // DB
  [30, 43], // DL
];

const EDGE_NAMES = [
  'UF', 'UR', 'UB', 'UL',
  'FR', 'RB', 'BL', 'LF',
  'DF', 'DR', 'DB', 'DL',
] as const;

/** Adjacent sticker pairs along each face's rows/cols for block-building detection */
const ADJACENT_PAIRS: readonly [number, number][] = [
  [0, 1], [1, 2], // U top bar
  [6, 7], [7, 8], // U front bar
  [18, 19], [24, 25], // F top & bottom bars
  [9, 10], [15, 16], // R top & bottom bars
  [27, 28], [33, 34], // D front & back bars
  [36, 37], [45, 46], // L & B top bars
];

export const ENGINEERED_FEATURE_NAMES: readonly string[] = [
  // 0..5: Per-face solved sticker ratio
  'Face U Match %',
  'Face R Match %',
  'Face F Match %',
  'Face D Match %',
  'Face L Match %',
  'Face B Match %',
  // 6..13: 8 corner cubie scores
  ...CORNER_NAMES.map((n) => `Corner ${n}`),
  // 14..25: 12 edge cubie scores
  ...EDGE_NAMES.map((n) => `Edge ${n}`),
  // 26..29: 4 D-cross edges
  'Cross DF', 'Cross DR', 'Cross DB', 'Cross DL',
  // 30..33: 4 F2L corner+edge slot pairs
  'F2L Slot FR', 'F2L Slot RB', 'F2L Slot BL', 'F2L Slot LF',
  // 34..37: 4 U-cross edge orientations
  'Top Edge UF Orient', 'Top Edge UR Orient', 'Top Edge UB Orient', 'Top Edge UL Orient',
  // 38..41: 4 U-corner orientations
  'Top Corner UFR Orient', 'Top Corner UFL Orient', 'Top Corner ULB Orient', 'Top Corner URB Orient',
  // 42..47: 6 macro stage completion ratios
  'Stage: Bottom Cross',
  'Stage: Bottom Layer',
  'Stage: Middle Layer',
  'Stage: Top Cross',
  'Stage: Top Face (OLL)',
  'Overall Solved Ratio',
  // 48..59: 12 adjacent block-pair matches
  'Bar U-Back-L', 'Bar U-Back-R', 'Bar U-Front-L', 'Bar U-Front-R',
  'Bar F-Top', 'Bar F-Bottom', 'Bar R-Top', 'Bar R-Bottom',
  'Bar D-Front', 'Bar D-Back', 'Bar L-Top', 'Bar B-Top',
];

export const ONEHOT_DIM = 48 * 6; // 288
export const ENGINEERED_DIM = ENGINEERED_FEATURE_NAMES.length; // 60

export function getFeatureDimension(encoding: FeatureEncoding): number {
  if (encoding === 'facelet-onehot') return ONEHOT_DIM;
  if (encoding === 'cubie-engineered') return ENGINEERED_DIM;
  return ONEHOT_DIM + ENGINEERED_DIM;
}

export function getFeatureNames(encoding: FeatureEncoding): string[] {
  if (encoding === 'cubie-engineered') return [...ENGINEERED_FEATURE_NAMES];
  const oneHotNames: string[] = [];
  const faces = ['U', 'R', 'F', 'D', 'L', 'B'];
  for (const idx of NON_CENTER_INDICES) {
    const f = faces[Math.floor(idx / 9)];
    const pos = (idx % 9) + 1;
    for (let c = 0; c < 6; c++) {
      oneHotNames.push(`${f}${pos}=${faces[c]}`);
    }
  }
  if (encoding === 'facelet-onehot') return oneHotNames;
  return [...oneHotNames, ...ENGINEERED_FEATURE_NAMES];
}

function writeOneHot(facelets: FaceletArray, out: Float32Array, offset: number) {
  for (let i = 0; i < 48; i++) {
    const color = facelets[NON_CENTER_INDICES[i]];
    const base = offset + i * 6;
    out[base] = 0;
    out[base + 1] = 0;
    out[base + 2] = 0;
    out[base + 3] = 0;
    out[base + 4] = 0;
    out[base + 5] = 0;
    out[base + color] = 1;
  }
}

function writeEngineered(facelets: FaceletArray, out: Float32Array, offset: number) {
  const centers = [
    facelets[4],
    facelets[13],
    facelets[22],
    facelets[31],
    facelets[40],
    facelets[49],
  ];

  // 0..5: Per-face solved sticker ratio (excluding fixed center -> /8)
  let totalMatches = 0;
  for (let f = 0; f < 6; f++) {
    const base = f * 9;
    const c = centers[f];
    let m = 0;
    for (let i = 0; i < 9; i++) {
      if (i !== 4 && facelets[base + i] === c) m++;
    }
    totalMatches += m;
    out[offset + f] = m / 8;
  }

  // 6..13: 8 corner cubies (1.0 solved, 0.5 in home slot twisted, 0 misplaced)
  let solvedBottomCorners = 0;
  for (let i = 0; i < 8; i++) {
    const [a, b, c] = CORNER_FACELETS[i];
    const expA = centers[Math.floor(a / 9)];
    const expB = centers[Math.floor(b / 9)];
    const expC = centers[Math.floor(c / 9)];
    const actA = facelets[a];
    const actB = facelets[b];
    const actC = facelets[c];

    let score = 0;
    if (actA === expA && actB === expB && actC === expC) {
      score = 1;
      if (i >= 4) solvedBottomCorners++;
    } else if (
      (actA === expA || actA === expB || actA === expC) &&
      (actB === expA || actB === expB || actB === expC) &&
      (actC === expA || actC === expB || actC === expC)
    ) {
      score = 0.5;
    }
    out[offset + 6 + i] = score;
  }

  // 14..25: 12 edge cubies (1.0 solved, 0.5 flipped in home slot, 0 misplaced)
  let solvedMiddleEdges = 0;
  let solvedCrossEdges = 0;
  for (let i = 0; i < 12; i++) {
    const [a, b] = EDGE_FACELETS[i];
    const expA = centers[Math.floor(a / 9)];
    const expB = centers[Math.floor(b / 9)];
    const actA = facelets[a];
    const actB = facelets[b];

    let score = 0;
    if (actA === expA && actB === expB) {
      score = 1;
      if (i >= 4 && i <= 7) solvedMiddleEdges++;
      if (i >= 8) solvedCrossEdges++;
    } else if (actA === expB && actB === expA) {
      score = 0.5;
    }
    out[offset + 14 + i] = score;
  }

  // 26..29: 4 D-cross edges (edges 8..11)
  out[offset + 26] = out[offset + 14 + 8];
  out[offset + 27] = out[offset + 14 + 9];
  out[offset + 28] = out[offset + 14 + 10];
  out[offset + 29] = out[offset + 14 + 11];

  // 30..33: 4 F2L corner+edge slot pairs (DFR+FR, DRB+RB, DLB+BL, DFL+LF)
  out[offset + 30] = (out[offset + 6 + 4] + out[offset + 14 + 4]) * 0.5;
  out[offset + 31] = (out[offset + 6 + 7] + out[offset + 14 + 5]) * 0.5;
  out[offset + 32] = (out[offset + 6 + 6] + out[offset + 14 + 6]) * 0.5;
  out[offset + 33] = (out[offset + 6 + 5] + out[offset + 14 + 7]) * 0.5;

  // 34..37: 4 U-cross edge orientations
  const uCenter = centers[0];
  const uEdgeFacelets = [7, 5, 1, 3];
  let uCrossOriented = 0;
  for (let i = 0; i < 4; i++) {
    const ok = facelets[uEdgeFacelets[i]] === uCenter ? 1 : 0;
    out[offset + 34 + i] = ok;
    uCrossOriented += ok;
  }

  // 38..41: 4 U-corner orientations
  const uCornerFacelets = [8, 6, 0, 2];
  let uCornersOriented = 0;
  for (let i = 0; i < 4; i++) {
    const ok = facelets[uCornerFacelets[i]] === uCenter ? 1 : 0;
    out[offset + 38 + i] = ok;
    uCornersOriented += ok;
  }

  // 42..47: 6 macro stage completion ratios
  out[offset + 42] = solvedCrossEdges / 4; // Bottom Cross
  out[offset + 43] = (solvedCrossEdges + solvedBottomCorners) / 8; // Bottom Layer
  out[offset + 44] = solvedMiddleEdges / 4; // Middle Layer
  out[offset + 45] = uCrossOriented / 4; // Top Cross
  out[offset + 46] = (uCrossOriented + uCornersOriented) / 8; // Top OLL
  out[offset + 47] = totalMatches / 48; // Overall Solved Ratio

  // 48..59: 12 adjacent block-pair match flags
  for (let i = 0; i < 12; i++) {
    const [a, b] = ADJACENT_PAIRS[i];
    out[offset + 48 + i] = facelets[a] === facelets[b] ? 1 : 0;
  }
}

export function encodeFacelets(
  facelets: FaceletArray,
  encoding: FeatureEncoding,
  out?: Float32Array
): Float32Array {
  const dim = getFeatureDimension(encoding);
  const buf = out && out.length === dim ? out : new Float32Array(dim);

  if (encoding === 'facelet-onehot') {
    writeOneHot(facelets, buf, 0);
  } else if (encoding === 'cubie-engineered') {
    writeEngineered(facelets, buf, 0);
  } else {
    writeOneHot(facelets, buf, 0);
    writeEngineered(facelets, buf, ONEHOT_DIM);
  }
  return buf;
}

/** Encodes a batch of FaceletArrays into a flat row-major Float32Array(n * dim) */
export function encodeBatch(
  batch: FaceletArray[],
  encoding: FeatureEncoding
): Float32Array {
  const dim = getFeatureDimension(encoding);
  const out = new Float32Array(batch.length * dim);
  const tmp = new Float32Array(dim);
  for (let i = 0; i < batch.length; i++) {
    encodeFacelets(batch[i], encoding, tmp);
    out.set(tmp, i * dim);
  }
  return out;
}
