import {
  Axis,
  CubeState,
  Cubie,
  Face,
  FaceColors,
  MoveModifier,
  MoveNotation,
  ParsedMove,
  SliceFace,
  SOLVED_FACE_COLOR,
  StickerColor,
} from './types';

interface FaceSpec {
  axis: Axis;
  layer: -1 | 0 | 1;
  /** Quarter turn sign around the positive Three.js axis for a standard clockwise move */
  cwQuarterTurn: -1 | 1;
}

export const SLICE_SPECS: Record<SliceFace, FaceSpec> = {
  U: { axis: 'y', layer: 1, cwQuarterTurn: -1 },
  D: { axis: 'y', layer: -1, cwQuarterTurn: 1 },
  R: { axis: 'x', layer: 1, cwQuarterTurn: -1 },
  L: { axis: 'x', layer: -1, cwQuarterTurn: 1 },
  F: { axis: 'z', layer: 1, cwQuarterTurn: -1 },
  B: { axis: 'z', layer: -1, cwQuarterTurn: 1 },
  M: { axis: 'x', layer: 0, cwQuarterTurn: 1 }, // follows L
  E: { axis: 'y', layer: 0, cwQuarterTurn: 1 }, // follows D
  S: { axis: 'z', layer: 0, cwQuarterTurn: -1 }, // follows F
};

export const OUTER_FACES: Face[] = ['U', 'D', 'R', 'L', 'F', 'B'];

const FACE_TO_NORMAL: Record<Face, [number, number, number]> = {
  U: [0, 1, 0],
  D: [0, -1, 0],
  R: [1, 0, 0],
  L: [-1, 0, 0],
  F: [0, 0, 1],
  B: [0, 0, -1],
};

function normalToFace(v: [number, number, number]): Face {
  const [x, y, z] = v;
  if (y === 1) return 'U';
  if (y === -1) return 'D';
  if (x === 1) return 'R';
  if (x === -1) return 'L';
  if (z === 1) return 'F';
  return 'B';
}

/**
 * Rotates an integer 3D vector by +90° (dir = 1) or -90° (dir = -1) around axis
 * following Three.js right-handed coordinate conventions.
 */
function rotateVec90(
  [x, y, z]: [number, number, number],
  axis: Axis,
  dir: 1 | -1
): [number, number, number] {
  if (axis === 'x') {
    // y' = y cos - z sin, z' = y sin + z cos
    return dir === 1 ? [x, -z, y] : [x, z, -y];
  }
  if (axis === 'y') {
    // x' = x cos + z sin, z' = -x sin + z cos
    return dir === 1 ? [z, y, -x] : [-z, y, x];
  }
  // axis === 'z': x' = x cos - y sin, y' = x sin + y cos
  return dir === 1 ? [-y, x, z] : [y, -x, z];
}

function rotateVec(
  vec: [number, number, number],
  axis: Axis,
  quarterTurns: -1 | 1 | 2
): [number, number, number] {
  if (quarterTurns === 2) {
    return rotateVec90(rotateVec90(vec, axis, 1), axis, 1);
  }
  return rotateVec90(vec, axis, quarterTurns);
}

/** Creates a fresh solved 3x3x3 cube state */
export function createSolvedCube(): CubeState {
  const cubies: Cubie[] = [];
  for (let x = -1; x <= 1; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = -1; z <= 1; z++) {
        const stickers: FaceColors = {};
        if (y === 1) stickers.U = SOLVED_FACE_COLOR.U;
        if (y === -1) stickers.D = SOLVED_FACE_COLOR.D;
        if (x === 1) stickers.R = SOLVED_FACE_COLOR.R;
        if (x === -1) stickers.L = SOLVED_FACE_COLOR.L;
        if (z === 1) stickers.F = SOLVED_FACE_COLOR.F;
        if (z === -1) stickers.B = SOLVED_FACE_COLOR.B;

        cubies.push({
          id: `${x},${y},${z}`,
          position: [x, y, z],
          stickers,
        });
      }
    }
  }
  return { cubies };
}

export function cloneCubeState(state: CubeState): CubeState {
  return {
    cubies: state.cubies.map((c) => ({
      id: c.id,
      position: [c.position[0], c.position[1], c.position[2]],
      stickers: { ...c.stickers },
    })),
  };
}

/** Parse a single Singmaster move string into structured geometry metadata */
export function parseMove(notation: string): ParsedMove {
  const trimmed = notation.trim();
  const face = trimmed[0] as SliceFace;
  const mod = (trimmed.slice(1) || '') as MoveModifier;
  const spec = SLICE_SPECS[face];
  if (!spec || (mod !== '' && mod !== "'" && mod !== '2')) {
    throw new Error(`Invalid Rubik's cube move notation: "${notation}"`);
  }

  let quarterTurns: -1 | 1 | 2;
  if (mod === '2') {
    quarterTurns = 2;
  } else if (mod === "'") {
    quarterTurns = (spec.cwQuarterTurn * -1) as -1 | 1;
  } else {
    quarterTurns = spec.cwQuarterTurn;
  }

  return {
    notation: `${face}${mod}` as MoveNotation,
    face,
    axis: spec.axis,
    layer: spec.layer,
    quarterTurns,
    clockwise: mod !== "'",
    isDouble: mod === '2',
  };
}

export function parseMoveSequence(sequence: string): MoveNotation[] {
  const trimmed = sequence.trim();
  if (!trimmed) return [];
  return trimmed.split(/\s+/).map((token) => parseMove(token).notation);
}

/** Compute the inverse of a move (e.g., R -> R', R' -> R, R2 -> R2) */
export function invertMove(notation: MoveNotation): MoveNotation {
  const parsed = parseMove(notation);
  if (parsed.isDouble) return notation;
  return (parsed.clockwise ? `${parsed.face}'` : parsed.face) as MoveNotation;
}

/** Invert an entire sequence of moves */
export function invertSequence(moves: MoveNotation[]): MoveNotation[] {
  return [...moves].reverse().map(invertMove);
}

/** Convert an axis + layer + signed quarterTurn (+1 or -1) into its Singmaster MoveNotation */
export function axisLayerTurnToMove(
  axis: Axis,
  layer: -1 | 0 | 1,
  quarterTurn: 1 | -1
): MoveNotation {
  for (const face of Object.keys(SLICE_SPECS) as SliceFace[]) {
    const spec = SLICE_SPECS[face];
    if (spec.axis === axis && spec.layer === layer) {
      return (spec.cwQuarterTurn === quarterTurn ? face : `${face}'`) as MoveNotation;
    }
  }
  throw new Error(`No move matches axis=${axis}, layer=${layer}`);
}

/** Apply a single move immutably to a CubeState */
export function applyMove(state: CubeState, notation: MoveNotation): CubeState {
  const { axis, layer, quarterTurns } = parseMove(notation);
  const axisIdx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;

  const cubies = state.cubies.map((cubie) => {
    if (cubie.position[axisIdx] !== layer) {
      return cubie;
    }

    const nextPos = rotateVec(cubie.position, axis, quarterTurns);
    const nextStickers: FaceColors = {};

    for (const [faceKey, color] of Object.entries(cubie.stickers) as [Face, StickerColor][]) {
      const nextNormal = rotateVec(FACE_TO_NORMAL[faceKey], axis, quarterTurns);
      const nextFace = normalToFace(nextNormal);
      nextStickers[nextFace] = color;
    }

    return {
      id: cubie.id,
      position: nextPos,
      stickers: nextStickers,
    };
  });

  return { cubies };
}

/** Apply a sequence of moves immutably */
export function applyMoves(state: CubeState, moves: MoveNotation[]): CubeState {
  return moves.reduce((acc, move) => applyMove(acc, move), state);
}

/** Expand double moves (e.g. R2 -> R, R) or keep as-is */
export function expandDoubleMoves(moves: MoveNotation[]): MoveNotation[] {
  const out: MoveNotation[] = [];
  for (const m of moves) {
    const p = parseMove(m);
    if (p.isDouble) {
      out.push(p.face, p.face);
    } else {
      out.push(m);
    }
  }
  return out;
}

/** Simplify adjacent same-face moves (e.g., R R -> R2, R R' -> empty, R R R -> R') */
export function simplifyMoves(moves: MoveNotation[]): MoveNotation[] {
  const stack: { face: SliceFace; turns: number }[] = [];

  for (const m of moves) {
    const p = parseMove(m);
    const delta = p.isDouble ? 2 : p.clockwise ? 1 : 3; // mod 4 clockwise turns
    const top = stack[stack.length - 1];
    if (top && top.face === p.face) {
      top.turns = (top.turns + delta) % 4;
      if (top.turns === 0) stack.pop();
    } else {
      stack.push({ face: p.face, turns: delta });
    }
  }

  return stack.map(({ face, turns }) => {
    if (turns === 1) return face as MoveNotation;
    if (turns === 2) return `${face}2` as MoveNotation;
    return `${face}'` as MoveNotation;
  });
}

/** Find sticker color at a specific cubie coordinate and face */
export function getStickerAt(
  state: CubeState,
  pos: [number, number, number],
  face: Face
): StickerColor {
  const cubie = state.cubies.find(
    (c) => c.position[0] === pos[0] && c.position[1] === pos[1] && c.position[2] === pos[2]
  );
  const color = cubie?.stickers[face];
  if (!color) {
    throw new Error(`No sticker at position (${pos.join(',')}) on face ${face}`);
  }
  return color;
}

/** Get the 6 current center colors (handles middle slice turns gracefully) */
export function getCenterColors(state: CubeState): Record<Face, StickerColor> {
  return {
    U: getStickerAt(state, [0, 1, 0], 'U'),
    D: getStickerAt(state, [0, -1, 0], 'D'),
    R: getStickerAt(state, [1, 0, 0], 'R'),
    L: getStickerAt(state, [-1, 0, 0], 'L'),
    F: getStickerAt(state, [0, 0, 1], 'F'),
    B: getStickerAt(state, [0, 0, -1], 'B'),
  };
}

/**
 * Checks whether every face has 9 stickers of a single uniform color.
 * Works regardless of global cube orientation (e.g. after M/E/S moves).
 */
export function isCubeSolved(state: CubeState): boolean {
  const centers = getCenterColors(state);
  for (const cubie of state.cubies) {
    for (const [faceKey, color] of Object.entries(cubie.stickers) as [Face, StickerColor][]) {
      if (color !== centers[faceKey]) {
        return false;
      }
    }
  }
  return true;
}

/**
 * Exports the standard Kociemba 54-character facelet string:
 * Order: U1..U9, R1..R9, F1..F9, D1..D9, L1..L9, B1..B9
 * Colors are mapped relative to the current center sticker of each face.
 */
export function toKociembaFaceletString(state: CubeState): string {
  const centers = getCenterColors(state);
  const colorToFace = new Map<StickerColor, Face>();
  for (const face of OUTER_FACES) {
    colorToFace.set(centers[face], face);
  }

  const readFace = (positions: [number, number, number][], face: Face): string =>
    positions
      .map((pos) => {
        const color = getStickerAt(state, pos, face);
        const mapped = colorToFace.get(color);
        if (!mapped) throw new Error(`Unmapped color ${color}`);
        return mapped;
      })
      .join('');

  // U: y = 1, rows z = -1..1, cols x = -1..1
  const uPos: [number, number, number][] = [];
  for (const z of [-1, 0, 1]) for (const x of [-1, 0, 1]) uPos.push([x, 1, z]);

  // R: x = 1, rows y = 1..-1, cols z = 1..-1
  const rPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const z of [1, 0, -1]) rPos.push([1, y, z]);

  // F: z = 1, rows y = 1..-1, cols x = -1..1
  const fPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const x of [-1, 0, 1]) fPos.push([x, y, 1]);

  // D: y = -1, rows z = 1..-1, cols x = -1..1
  const dPos: [number, number, number][] = [];
  for (const z of [1, 0, -1]) for (const x of [-1, 0, 1]) dPos.push([x, -1, z]);

  // L: x = -1, rows y = 1..-1, cols z = -1..1
  const lPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const z of [-1, 0, 1]) lPos.push([-1, y, z]);

  // B: z = -1, rows y = 1..-1, cols x = 1..-1
  const bPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const x of [1, 0, -1]) bPos.push([x, y, -1]);

  return (
    readFace(uPos, 'U') +
    readFace(rPos, 'R') +
    readFace(fPos, 'F') +
    readFace(dPos, 'D') +
    readFace(lPos, 'L') +
    readFace(bPos, 'B')
  );
}

/**
 * Reconstructs a CubeState from a standard 54-character Kociemba facelet string
 * (`U1..U9 R1..R9 F1..F9 D1..D9 L1..L9 B1..B9`).
 * Validates facelet characters, sticker counts (9 per color), and distinct centers.
 */
export function fromKociembaFaceletString(facelets: string): CubeState {
  const clean = facelets.trim().toUpperCase();
  if (clean.length !== 54) {
    throw new Error(`Expected 54 facelets, got ${clean.length}`);
  }

  const counts: Record<Face, number> = { U: 0, R: 0, F: 0, D: 0, L: 0, B: 0 };
  for (const ch of clean) {
    if (!(ch in counts)) {
      throw new Error(`Invalid facelet character: "${ch}"`);
    }
    counts[ch as Face]++;
  }
  for (const face of OUTER_FACES) {
    if (counts[face] !== 9) {
      throw new Error(`Expected 9 "${face}" facelets, got ${counts[face]}`);
    }
  }

  // Verify the 6 centers are distinct
  const centerChars = [4, 13, 22, 31, 40, 49].map((idx) => clean[idx]);
  if (new Set(centerChars).size !== 6) {
    throw new Error('Facelet centers must all be distinct');
  }

  const solved = createSolvedCube();
  const byPos = new Map<string, Cubie>();
  for (const c of solved.cubies) {
    byPos.set(c.position.join(','), {
      id: c.id,
      position: [...c.position] as [number, number, number],
      stickers: {},
    });
  }

  const writeFace = (positions: [number, number, number][], face: Face, offset: number) => {
    positions.forEach((pos, idx) => {
      const letter = clean[offset + idx] as Face;
      const color = SOLVED_FACE_COLOR[letter];
      const cubie = byPos.get(pos.join(','));
      if (!cubie) throw new Error(`Missing cubie at ${pos.join(',')}`);
      cubie.stickers[face] = color;
    });
  };

  const uPos: [number, number, number][] = [];
  for (const z of [-1, 0, 1]) for (const x of [-1, 0, 1]) uPos.push([x, 1, z]);
  const rPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const z of [1, 0, -1]) rPos.push([1, y, z]);
  const fPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const x of [-1, 0, 1]) fPos.push([x, y, 1]);
  const dPos: [number, number, number][] = [];
  for (const z of [1, 0, -1]) for (const x of [-1, 0, 1]) dPos.push([x, -1, z]);
  const lPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const z of [-1, 0, 1]) lPos.push([-1, y, z]);
  const bPos: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const x of [1, 0, -1]) bPos.push([x, y, -1]);

  writeFace(uPos, 'U', 0);
  writeFace(rPos, 'R', 9);
  writeFace(fPos, 'F', 18);
  writeFace(dPos, 'D', 27);
  writeFace(lPos, 'L', 36);
  writeFace(bPos, 'B', 45);

  // Assign stable solved-home IDs based on each cubie's unique sticker-color signature
  const signatureToId = new Map<string, string>();
  for (const c of solved.cubies) {
    const sig = Object.values(c.stickers).sort().join('');
    signatureToId.set(sig, c.id);
  }

  const cubies = Array.from(byPos.values()).map((c) => {
    const sig = Object.values(c.stickers).sort().join('');
    return {
      ...c,
      id: signatureToId.get(sig) ?? c.position.join(','),
    };
  });

  return { cubies };
}

// ============================================================================
// High-Performance Unified Uint8Array(54) Facelet Engine (Zero-GC Transitions)
// Derived directly from SLICE_SPECS + rotateVec above so there is ONE single
// source of truth for cube physics across 3D UI, classic solvers, and ML/RL.
// ============================================================================

export type FaceletArray = Uint8Array;

export const QTM_MOVES: readonly MoveNotation[] = [
  'U', "U'", 'R', "R'", 'F', "F'", 'D', "D'", 'L', "L'", 'B', "B'",
];

export const HTM_MOVES: readonly MoveNotation[] = [
  'U', "U'", 'U2',
  'R', "R'", 'R2',
  'F', "F'", 'F2',
  'D', "D'", 'D2',
  'L', "L'", 'L2',
  'B', "B'", 'B2',
];

export const QTM_INVERSE_INDEX: readonly number[] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10];
export const HTM_INVERSE_INDEX: readonly number[] = [
  1, 0, 2,
  4, 3, 5,
  7, 6, 8,
  10, 9, 11,
  13, 12, 14,
  16, 15, 17,
];

const KOCIEMBA_FACE_ORDER: readonly Face[] = ['U', 'R', 'F', 'D', 'L', 'B'];
const FACE_CHAR_TO_ID: Record<Face, number> = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };
const FACE_ID_TO_CHAR: readonly Face[] = ['U', 'R', 'F', 'D', 'L', 'B'];

const FACELET_COORDS: { pos: [number, number, number]; face: Face }[] = (() => {
  const list: { pos: [number, number, number]; face: Face }[] = [];
  for (const z of [-1, 0, 1]) for (const x of [-1, 0, 1]) list.push({ pos: [x, 1, z], face: 'U' });
  for (const y of [1, 0, -1]) for (const z of [1, 0, -1]) list.push({ pos: [1, y, z], face: 'R' });
  for (const y of [1, 0, -1]) for (const x of [-1, 0, 1]) list.push({ pos: [x, y, 1], face: 'F' });
  for (const z of [1, 0, -1]) for (const x of [-1, 0, 1]) list.push({ pos: [x, -1, z], face: 'D' });
  for (const y of [1, 0, -1]) for (const z of [-1, 0, 1]) list.push({ pos: [-1, y, z], face: 'L' });
  for (const y of [1, 0, -1]) for (const x of [1, 0, -1]) list.push({ pos: [x, y, -1], face: 'B' });
  return list;
})();

const COORD_TO_FACELET_INDEX = new Map<string, number>();
FACELET_COORDS.forEach((entry, idx) => {
  COORD_TO_FACELET_INDEX.set(`${entry.pos[0]},${entry.pos[1]},${entry.pos[2]}:${entry.face}`, idx);
});

/** Precompute exact 54-byte gather permutation table for any Singmaster move directly from rotateVec */
function buildMovePermutation(notation: MoveNotation): Uint8Array {
  const { axis, layer, quarterTurns } = parseMove(notation);
  const axisIdx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
  const perm = new Uint8Array(54);
  for (let i = 0; i < 54; i++) perm[i] = i;

  for (let srcIdx = 0; srcIdx < 54; srcIdx++) {
    const { pos, face } = FACELET_COORDS[srcIdx];
    if (pos[axisIdx] !== layer) continue;

    const dstPos = rotateVec(pos, axis, quarterTurns);
    const dstNormal = rotateVec(FACE_TO_NORMAL[face], axis, quarterTurns);
    const dstFace = normalToFace(dstNormal);
    const dstIdx = COORD_TO_FACELET_INDEX.get(`${dstPos[0]},${dstPos[1]},${dstPos[2]}:${dstFace}`);
    if (dstIdx === undefined) throw new Error(`Invalid permutation for ${notation}`);
    perm[dstIdx] = srcIdx;
  }
  return perm;
}

const ALL_MOVE_PERMS = new Map<MoveNotation, Uint8Array>();
const ALL_SLICE_FACES: SliceFace[] = ['U', 'D', 'R', 'L', 'F', 'B', 'M', 'E', 'S'];
for (const sf of ALL_SLICE_FACES) {
  for (const mod of ['', "'", '2'] as MoveModifier[]) {
    const notation = `${sf}${mod}` as MoveNotation;
    ALL_MOVE_PERMS.set(notation, buildMovePermutation(notation));
  }
}

const QTM_PERMS: readonly Uint8Array[] = QTM_MOVES.map((m) => ALL_MOVE_PERMS.get(m)!);
const HTM_PERMS: readonly Uint8Array[] = HTM_MOVES.map((m) => ALL_MOVE_PERMS.get(m)!);

/** Creates a solved 54-byte facelet array (0..8=0, 9..17=1, ..., 45..53=5) */
export function createSolvedFacelets(): FaceletArray {
  const arr = new Uint8Array(54);
  for (let f = 0; f < 6; f++) {
    arr.fill(f, f * 9, f * 9 + 9);
  }
  return arr;
}

/** Converts a CubeState to its canonical 54-byte Uint8Array relative to current centers */
export function cubeStateToFacelets(state: CubeState): FaceletArray {
  const str = toKociembaFaceletString(state);
  const arr = new Uint8Array(54);
  for (let i = 0; i < 54; i++) {
    arr[i] = FACE_CHAR_TO_ID[str[i] as Face];
  }
  return arr;
}

/** Converts a 54-byte Uint8Array back into a full 27-cubie CubeState */
export function faceletsToCubeState(facelets: FaceletArray): CubeState {
  let str = '';
  for (let i = 0; i < 54; i++) {
    str += FACE_ID_TO_CHAR[facelets[i]];
  }
  return fromKociembaFaceletString(str);
}

/** Applies a Singmaster move to a 54-byte FaceletArray using precomputed permutation tables */
export function applyFaceletMove(
  src: FaceletArray,
  notation: MoveNotation,
  dst: FaceletArray = new Uint8Array(54)
): FaceletArray {
  const perm = ALL_MOVE_PERMS.get(notation);
  if (!perm) throw new Error(`Unknown move notation: ${notation}`);
  for (let i = 0; i < 54; i++) {
    dst[i] = src[perm[i]];
  }
  return dst;
}

/** Zero-allocation indexed move application for ML training & batched Beam/A* search */
export function applyFaceletMoveByIndex(
  src: FaceletArray,
  moveIdx: number,
  actionSpace: 12 | 18 = 12,
  dst: FaceletArray = new Uint8Array(54)
): FaceletArray {
  const perm = actionSpace === 12 ? QTM_PERMS[moveIdx] : HTM_PERMS[moveIdx];
  for (let i = 0; i < 54; i++) {
    dst[i] = src[perm[i]];
  }
  return dst;
}

/** Checks whether all 9 stickers on each of the 6 faces match their face center */
export function isFaceletsSolved(facelets: FaceletArray): boolean {
  for (let f = 0; f < 6; f++) {
    const base = f * 9;
    const center = facelets[base + 4];
    for (let i = 0; i < 9; i++) {
      if (facelets[base + i] !== center) return false;
    }
  }
  return true;
}

/** Fast deterministic string key for 54-facelet duplicate-state detection in Beam/A* search */
export function hashFacelets(facelets: FaceletArray): string {
  // Pack 2 base-6 digits per char (0..35 -> char code 48..83) for compact 27-char lossless key!
  let key = '';
  for (let i = 0; i < 54; i += 2) {
    key += String.fromCharCode(48 + facelets[i] * 6 + facelets[i + 1]);
  }
  return key;
}

export function getActionMoves(actionSpace: 12 | 18): readonly MoveNotation[] {
  return actionSpace === 12 ? QTM_MOVES : HTM_MOVES;
}

export function getInverseActionIndex(moveIdx: number, actionSpace: 12 | 18): number {
  return actionSpace === 12 ? QTM_INVERSE_INDEX[moveIdx] : HTM_INVERSE_INDEX[moveIdx];
}

export { KOCIEMBA_FACE_ORDER };

/** Generate a clean WCA-style random scramble with no redundant consecutive faces */
export function generateScramble(length = 20): MoveNotation[] {
  const moves: MoveNotation[] = [];
  const mods: MoveModifier[] = ['', "'", '2'];
  let prevAxis: Axis | null = null;
  let prevFace: Face | null = null;

  while (moves.length < length) {
    const face = OUTER_FACES[Math.floor(Math.random() * OUTER_FACES.length)];
    const axis = SLICE_SPECS[face].axis;

    // Avoid repeating same face or oscillating on opposite faces redundantly
    if (face === prevFace) continue;
    if (prevAxis === axis && moves.length >= 2) {
      const twoBackAxis = SLICE_SPECS[parseMove(moves[moves.length - 2]).face].axis;
      if (twoBackAxis === axis) continue;
    }

    const mod = mods[Math.floor(Math.random() * mods.length)];
    moves.push(`${face}${mod}` as MoveNotation);
    prevFace = face;
    prevAxis = axis;
  }

  return moves;
}
