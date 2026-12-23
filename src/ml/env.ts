import {
  applyFaceletMoveByIndex,
  createSolvedFacelets,
  FaceletArray,
  getInverseActionIndex,
} from '../core/cubeEngine';

/** Fast deterministic seeded PRNG (Mulberry32) */
export function createRng(seed = 1337): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface ScrambleSample {
  state: FaceletArray;
  lastMoveIdx: number;
  /** The exact inverse of lastMoveIdx (ground-truth target for EfficientCube!) */
  inverseMoveIdx: number;
  depth: number;
}

function getFaceGroup(moveIdx: number, actionSpace: 12 | 18): number {
  return actionSpace === 12 ? Math.floor(moveIdx / 2) : Math.floor(moveIdx / 3);
}

/**
 * Generates a clean non-backtracking random scramble trajectory of length `maxDepth`
 * starting from the solved state. Avoids repeating the same face consecutively or
 * redundant opposite-face triples (e.g. R L R).
 */
export function generateScrambleTrajectory(
  maxDepth: number,
  actionSpace: 12 | 18,
  rng: () => number
): ScrambleSample[] {
  const trajectory: ScrambleSample[] = [];
  let current = createSolvedFacelets();
  let prevFace = -1;
  let prevPrevFace = -1;

  for (let d = 1; d <= maxDepth; d++) {
    let moveIdx = 0;
    for (let guard = 0; guard < 32; guard++) {
      moveIdx = Math.floor(rng() * actionSpace);
      const face = getFaceGroup(moveIdx, actionSpace);
      if (face === prevFace) continue;
      // Opposite faces in Kociemba order (U=0/D=3, R=1/L=4, F=2/B=5) share axis (face % 3)
      if (prevFace >= 0 && prevPrevFace >= 0 && face % 3 === prevFace % 3 && prevPrevFace % 3 === face % 3) {
        continue;
      }
      break;
    }

    const next = applyFaceletMoveByIndex(current, moveIdx, actionSpace);
    const face = getFaceGroup(moveIdx, actionSpace);
    trajectory.push({
      state: next,
      lastMoveIdx: moveIdx,
      inverseMoveIdx: getInverseActionIndex(moveIdx, actionSpace),
      depth: d,
    });

    current = next;
    prevPrevFace = prevFace;
    prevFace = face;
  }

  return trajectory;
}

export interface EvalDepthBucket {
  depth: number;
  cubes: FaceletArray[];
}

/** Generates a deterministic held-out evaluation suite across depths 1..maxDepth */
export function generateEvalSuite(
  maxDepth: number,
  perDepth: number,
  actionSpace: 12 | 18,
  seed = 202612
): EvalDepthBucket[] {
  const rng = createRng(seed);
  const buckets: EvalDepthBucket[] = [];

  for (let d = 1; d <= maxDepth; d++) {
    const cubes: FaceletArray[] = [];
    for (let i = 0; i < perDepth; i++) {
      const traj = generateScrambleTrajectory(d, actionSpace, rng);
      cubes.push(traj[d - 1].state);
    }
    buckets.push({ depth: d, cubes });
  }

  return buckets;
}
