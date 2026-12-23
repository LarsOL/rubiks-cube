import { axisLayerTurnToMove, parseMove, SLICE_SPECS } from './cubeEngine';
import { Face, MoveNotation } from './types';

export type ViewFaceMap = Record<Face, Face>;

type Vec3 = [number, number, number];

const FACE_NORMALS: { face: Face; normal: Vec3 }[] = [
  { face: 'R', normal: [1, 0, 0] },
  { face: 'L', normal: [-1, 0, 0] },
  { face: 'U', normal: [0, 1, 0] },
  { face: 'D', normal: [0, -1, 0] },
  { face: 'F', normal: [0, 0, 1] },
  { face: 'B', normal: [0, 0, -1] },
];

const OPPOSITE_FACE: Record<Face, Face> = {
  U: 'D',
  D: 'U',
  R: 'L',
  L: 'R',
  F: 'B',
  B: 'F',
};

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-8) return [0, 0, 1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function faceToNormal(face: Face): Vec3 {
  return FACE_NORMALS.find((f) => f.face === face)!.normal;
}

function normalToFace(v: Vec3): Face {
  let bestFace: Face = 'F';
  let bestDot = -Infinity;
  for (const entry of FACE_NORMALS) {
    const d = dot(v, entry.normal);
    if (d > bestDot) {
      bestDot = d;
      bestFace = entry.face;
    }
  }
  return bestFace;
}

/**
 * Computes which world cube face corresponds to the viewer's current
 * Front, Back, Up, Down, Right, and Left from any 360° camera position & up vector
 * (including upside-down orientations).
 */
export function getViewRelativeFaces(cameraPos: Vec3, cameraUp: Vec3): ViewFaceMap {
  // Vector from origin toward the camera (outward normal of the face facing the viewer)
  const towardViewer = normalize(cameraPos);

  // Orthonormalize camera up perpendicular to towardViewer
  const upDot = dot(cameraUp, towardViewer);
  const orthoUp = normalize([
    cameraUp[0] - upDot * towardViewer[0],
    cameraUp[1] - upDot * towardViewer[1],
    cameraUp[2] - upDot * towardViewer[2],
  ]);

  // 1. Snap viewer's Front to the closest world face facing the camera
  const front = normalToFace(towardViewer);
  const frontNormal = faceToNormal(front);

  // 2. Snap viewer's Up to the closest world face orthogonal to Front
  let up: Face = 'U';
  let bestUpDot = -Infinity;
  for (const entry of FACE_NORMALS) {
    if (Math.abs(dot(entry.normal, frontNormal)) > 0.5) continue; // skip Front & Back
    const d = dot(orthoUp, entry.normal);
    if (d > bestUpDot) {
      bestUpDot = d;
      up = entry.face;
    }
  }

  // 3. Right = Up x Front (guaranteed right-handed orthogonal basis: (+Y) x (+Z) = (+X))
  const rightNormal = cross(faceToNormal(up), frontNormal);
  const right = normalToFace(rightNormal);

  return {
    F: front,
    B: OPPOSITE_FACE[front],
    U: up,
    D: OPPOSITE_FACE[up],
    R: right,
    L: OPPOSITE_FACE[right],
  };
}

/**
 * Translates a move written relative to the user's current view (e.g. "R" = right face on screen)
 * into the exact world Singmaster move on the cube model.
 */
export function mapViewMoveToWorld(move: MoveNotation, viewMap: ViewFaceMap): MoveNotation {
  const parsed = parseMove(move);
  const mod = parsed.isDouble ? '2' : parsed.clockwise ? '' : "'";

  if (
    parsed.face === 'U' ||
    parsed.face === 'D' ||
    parsed.face === 'R' ||
    parsed.face === 'L' ||
    parsed.face === 'F' ||
    parsed.face === 'B'
  ) {
    return `${viewMap[parsed.face]}${mod}` as MoveNotation;
  }

  // Middle slices follow their Singmaster reference outer face:
  // M follows L, E follows D, S follows F
  const refLocalFace: Face = parsed.face === 'M' ? 'L' : parsed.face === 'E' ? 'D' : 'F';
  const refWorldFace = viewMap[refLocalFace];
  const refSpec = SLICE_SPECS[refWorldFace];

  if (parsed.isDouble) {
    const base = axisLayerTurnToMove(refSpec.axis, 0, 1);
    return `${base[0]}2` as MoveNotation;
  }

  const targetQuarterTurn = (
    parsed.clockwise ? refSpec.cwQuarterTurn : refSpec.cwQuarterTurn * -1
  ) as 1 | -1;
  return axisLayerTurnToMove(refSpec.axis, 0, targetQuarterTurn);
}
