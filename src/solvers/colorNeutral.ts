import { applyMove, getCenterColors, parseMove } from '../core/cubeEngine';
import { CubeState, Cubie, Face, MoveNotation, StickerColor } from '../core/types';
import { SolverStep } from './types';

type Vec3 = [number, number, number];

export const ALL_BASE_FACES: readonly Face[] = ['D', 'U', 'F', 'B', 'R', 'L'] as const;

interface BaseOrientation {
  /** Maps a world cubie coordinate (x, y, z) into the virtual D-bottom frame */
  rotatePos: (p: Vec3) => Vec3;
  /** Maps a world face normal to its face in the virtual D-bottom frame */
  worldToVirtual: Record<Face, Face>;
  /** Inverse map: maps a virtual D-bottom face back to the world face */
  virtualToWorld: Record<Face, Face>;
}

/**
 * Six proper rigid-body rotations (det = +1 in SO(3)) mapping each world face
 * onto the virtual Bottom ('D') face while preserving right-handed CW turn sense.
 */
const ORIENTATIONS: Record<Face, BaseOrientation> = {
  D: {
    rotatePos: ([x, y, z]) => [x, y, z],
    worldToVirtual: { U: 'U', D: 'D', F: 'F', B: 'B', R: 'R', L: 'L' },
    virtualToWorld: { U: 'U', D: 'D', F: 'F', B: 'B', R: 'R', L: 'L' },
  },
  U: {
    // x2: 180° around X -> U becomes D, F becomes B, R stays R
    rotatePos: ([x, y, z]) => [x, (-y || 0) as -1 | 0 | 1, (-z || 0) as -1 | 0 | 1],
    worldToVirtual: { U: 'D', D: 'U', F: 'B', B: 'F', R: 'R', L: 'L' },
    virtualToWorld: { D: 'U', U: 'D', B: 'F', F: 'B', R: 'R', L: 'L' },
  },
  F: {
    // x': -90° around X -> F becomes D, U becomes F, B becomes U, D becomes B
    rotatePos: ([x, y, z]) => [x, (-z || 0) as -1 | 0 | 1, y],
    worldToVirtual: { F: 'D', B: 'U', U: 'F', D: 'B', R: 'R', L: 'L' },
    virtualToWorld: { D: 'F', U: 'B', F: 'U', B: 'D', R: 'R', L: 'L' },
  },
  B: {
    // x: +90° around X -> B becomes D, F becomes U, D becomes F, U becomes B
    rotatePos: ([x, y, z]) => [x, z, (-y || 0) as -1 | 0 | 1],
    worldToVirtual: { B: 'D', F: 'U', D: 'F', U: 'B', R: 'R', L: 'L' },
    virtualToWorld: { D: 'B', U: 'F', F: 'D', B: 'U', R: 'R', L: 'L' },
  },
  R: {
    // z': -90° around Z -> R becomes D, L becomes U, U becomes R, D becomes L
    rotatePos: ([x, y, z]) => [y, (-x || 0) as -1 | 0 | 1, z],
    worldToVirtual: { R: 'D', L: 'U', U: 'R', D: 'L', F: 'F', B: 'B' },
    virtualToWorld: { D: 'R', U: 'L', R: 'U', L: 'D', F: 'F', B: 'B' },
  },
  L: {
    // z: +90° around Z -> L becomes D, R becomes U, D becomes R, U becomes L
    rotatePos: ([x, y, z]) => [(-y || 0) as -1 | 0 | 1, x, z],
    worldToVirtual: { L: 'D', R: 'U', D: 'R', U: 'L', F: 'F', B: 'B' },
    virtualToWorld: { D: 'L', U: 'R', R: 'D', L: 'U', F: 'F', B: 'B' },
  },
};

/** Rotates a CubeState rigidly so that `baseFace` sits on the virtual 'D' (Bottom) face */
export function conjugateCubeToBase(state: CubeState, baseFace: Face): CubeState {
  if (baseFace === 'D') return state;
  const { rotatePos, worldToVirtual } = ORIENTATIONS[baseFace];

  const cubies: Cubie[] = state.cubies.map((c) => {
    const stickers: Partial<Record<Face, StickerColor>> = {};
    for (const [face, color] of Object.entries(c.stickers) as [Face, StickerColor][]) {
      stickers[worldToVirtual[face]] = color;
    }
    return {
      id: c.id,
      position: rotatePos(c.position),
      stickers,
    };
  });

  return { cubies };
}

/** Maps a virtual D-bottom outer-face move back to the equivalent world move */
export function unconjugateMoveFromBase(move: MoveNotation, baseFace: Face): MoveNotation {
  if (baseFace === 'D') return move;
  const p = parseMove(move);
  const { virtualToWorld } = ORIENTATIONS[baseFace];
  const worldFace = virtualToWorld[p.face as Face];
  if (!worldFace) {
    throw new Error(`Unsupported slice move "${move}" in color-neutral conjugation`);
  }
  const mod = p.isDouble ? '2' : p.clockwise ? '' : "'";
  return `${worldFace}${mod}` as MoveNotation;
}

/** Maps all moves inside solver steps from the virtual D-bottom frame back to world notation */
export function unconjugateStepsFromBase(steps: SolverStep[], baseFace: Face): SolverStep[] {
  if (baseFace === 'D') return steps;
  return steps.map((step) => ({
    ...step,
    moves: step.moves.map((m) => unconjugateMoveFromBase(m, baseFace)),
  }));
}

const SIDE_EDGES: readonly { pos: Vec3; side: Face }[] = [
  { pos: [0, -1, 1], side: 'F' },
  { pos: [1, -1, 0], side: 'R' },
  { pos: [0, -1, -1], side: 'B' },
  { pos: [-1, -1, 0], side: 'L' },
];

const D_CORNERS: readonly { pos: Vec3; a: Face; b: Face }[] = [
  { pos: [1, -1, 1], a: 'F', b: 'R' },
  { pos: [1, -1, -1], a: 'R', b: 'B' },
  { pos: [-1, -1, -1], a: 'B', b: 'L' },
  { pos: [-1, -1, 1], a: 'L', b: 'F' },
];

const MID_EDGES: readonly { pos: Vec3; a: Face; b: Face }[] = [
  { pos: [1, 0, 1], a: 'F', b: 'R' },
  { pos: [1, 0, -1], a: 'R', b: 'B' },
  { pos: [-1, 0, -1], a: 'B', b: 'L' },
  { pos: [-1, 0, 1], a: 'L', b: 'F' },
];

function findCubie(state: CubeState, [x, y, z]: Vec3): Cubie | undefined {
  return state.cubies.find((c) => c.position[0] === x && c.position[1] === y && c.position[2] === z);
}

function countSolvedCrossEdges(state: CubeState, centers: Record<Face, StickerColor>): number {
  let count = 0;
  for (const { pos, side } of SIDE_EDGES) {
    const c = findCubie(state, pos);
    if (c && c.stickers.D === centers.D && c.stickers[side] === centers[side]) {
      count++;
    }
  }
  return count;
}

/**
 * Scores how much layer-by-layer / F2L progress already exists on the virtual 'D' face.
 * Prioritizes solved cross edges (including 1-turn-offset crosses), first-layer corners,
 * and middle-layer edges so the solver continues from the user's chosen starting color.
 */
function scoreVirtualBottomProgress(state: CubeState): number {
  const centers = getCenterColors(state);
  const directCross = countSolvedCrossEdges(state, centers);

  // Also check if a single D turn aligns an already-built cross (e.g. user hasn't aligned centers yet)
  let bestOffsetCross = directCross;
  if (directCross < 4) {
    for (const dMove of ['D', "D'", 'D2'] as MoveNotation[]) {
      const shifted = applyMove(state, dMove);
      const count = countSolvedCrossEdges(shifted, centers);
      if (count > bestOffsetCross) bestOffsetCross = count;
    }
  }

  let score = Math.max(directCross * 100, bestOffsetCross * 85);

  // First-layer corners seated cleanly
  let solvedCorners = 0;
  for (const { pos, a, b } of D_CORNERS) {
    const c = findCubie(state, pos);
    if (c && c.stickers.D === centers.D && c.stickers[a] === centers[a] && c.stickers[b] === centers[b]) {
      solvedCorners++;
    }
  }
  score += solvedCorners * 65;

  // Middle-layer / F2L edges (weighted strongly when cross is mostly complete)
  let solvedMid = 0;
  for (const { pos, a, b } of MID_EDGES) {
    const c = findCubie(state, pos);
    if (c && c.stickers[a] === centers[a] && c.stickers[b] === centers[b]) {
      solvedMid++;
    }
  }
  score += solvedMid * (directCross >= 3 ? 45 : 15);

  return score;
}

/**
 * Picks the best of the 6 faces to use as the solving base (cross face),
 * preserving any cross / first-layer / F2L progress the user has already made.
 * Falls back to 'D' on ties so standard scrambles behave predictably.
 */
export function selectBestBaseFace(state: CubeState): Face {
  let bestFace: Face = 'D';
  let bestScore = -1;

  for (const face of ALL_BASE_FACES) {
    const rotated = conjugateCubeToBase(state, face);
    const score = scoreVirtualBottomProgress(rotated);
    if (score > bestScore) {
      bestScore = score;
      bestFace = face;
    }
  }

  return bestFace;
}
