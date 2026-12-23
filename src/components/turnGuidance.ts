import { ParsedMove } from '../core/types';

export interface SliceGuidanceSpec {
  /** World center of the unlatched target slice plane (where ribbons sit) */
  position: [number, number, number];
  /** Proper right-handed rotation mapping canonical +Z plane onto the slice's axis */
  rotation: [number, number, number];
  /** Physical outward separation offset applied to an outer target slice */
  unlatchOffset: [number, number, number];
  /** Outward split gap applied to both outer layers when targeting a middle slice (M/E/S) */
  middleSplitGap: number;
  /** Subtle tactile anticipation twist (~4.2°) in the exact turn direction */
  anticipationRad: number;
  /** Orbital radius for the 2 minimal frosted-white curved ribbons */
  perimeterRadius: number;
  /** Signed angular sweep in radians (matches Three.js right-hand rotation) */
  sweepAngle: number;
  /** 2 opposing start angles (~PI apart) keeping the silhouette clean & visible from 360° */
  arrowStartAngles: number[];
  isDouble: boolean;
}

export interface CameraFocusPose {
  position: [number, number, number];
  up: [number, number, number];
}

const SLICE_OFFSET = 1.012;
const UNLATCH_DISTANCE = 0.095;
const MIDDLE_SPLIT_GAP = 0.055;
const ANTICIPATION_RAD = 0.073; // ~4.2 degrees

/**
 * Computes physical unlatch offset, anticipation twist, and 2 minimal frosted-white
 * curved ribbon arrow transforms for any outer or middle Rubik's cube move.
 */
export function computeSliceGuidanceSpec(move: ParsedMove): SliceGuidanceSpec {
  const isMiddle = move.layer === 0;
  const unlatchScalar = isMiddle ? 0 : move.layer * UNLATCH_DISTANCE;
  const planeOffset = move.layer * SLICE_OFFSET + unlatchScalar;

  const position: [number, number, number] =
    move.axis === 'x'
      ? [planeOffset, 0, 0]
      : move.axis === 'y'
        ? [0, planeOffset, 0]
        : [0, 0, planeOffset];

  const unlatchOffset: [number, number, number] =
    move.axis === 'x'
      ? [unlatchScalar, 0, 0]
      : move.axis === 'y'
        ? [0, unlatchScalar, 0]
        : [0, 0, unlatchScalar];

  // Proper right-handed rotation (det = +1) mapping canonical +Z axis to move.axis
  const rotation: [number, number, number] =
    move.axis === 'x'
      ? [0, Math.PI / 2, 0]
      : move.axis === 'y'
        ? [-Math.PI / 2, 0, 0]
        : [0, 0, 0];

  const sign = move.isDouble ? 1 : move.quarterTurns;
  const sweepAngle = (move.isDouble ? Math.PI * 0.34 : Math.PI * 0.28) * sign;

  // Center the two opposing ribbons around the top-right (+42°) and bottom-left (+222°)
  // quadrants so at least one ribbon always sits cleanly in open space outside the cube
  const centerA = Math.PI * 0.24;
  const startA = centerA - sweepAngle / 2;
  const arrowStartAngles = [startA, startA + Math.PI];

  return {
    position,
    rotation,
    unlatchOffset,
    middleSplitGap: isMiddle ? MIDDLE_SPLIT_GAP : 0,
    anticipationRad: ANTICIPATION_RAD * sign,
    // Cube corner diagonal is ~2.09; radius 2.24 clears every corner cleanly with zero clipping
    perimeterRadius: 2.24,
    sweepAngle,
    arrowStartAngles,
    isDouble: move.isDouble,
  };
}

/**
 * Computes an ideal studio 3/4 camera angle framing the target slice squarely
 * so the user can inspect and perform any move (especially Back, Bottom, or Left) effortlessly.
 */
export function computeFocusPoseForMove(move: ParsedMove): CameraFocusPose {
  switch (move.face) {
    case 'F':
      return { position: [4.1, 3.6, 8.9], up: [0, 1, 0] };
    case 'B':
      return { position: [-4.1, 3.6, -8.9], up: [0, 1, 0] };
    case 'R':
      return { position: [8.9, 3.6, 4.1], up: [0, 1, 0] };
    case 'L':
      return { position: [-8.9, 3.6, 4.1], up: [0, 1, 0] };
    case 'U':
      return { position: [4.3, 8.8, 4.3], up: [0, 1, 0] };
    case 'D':
      return { position: [4.3, -8.8, 4.3], up: [0, 1, 0] };
    case 'M':
      return { position: [3.8, 4.5, 8.7], up: [0, 1, 0] };
    case 'E':
      return { position: [6.8, 2.3, 7.6], up: [0, 1, 0] };
    case 'S':
      return { position: [7.8, 4.1, 5.2], up: [0, 1, 0] };
  }
}
