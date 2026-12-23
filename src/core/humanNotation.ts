import { parseMove } from './cubeEngine';
import { MoveNotation, SliceFace } from './types';

export interface HumanMoveGuide {
  notation: MoveNotation;
  faceName: string;
  directionLabel: string;
  degrees: 90 | 180;
  instruction: string;
  shortHint: string;
}

const FACE_NAMES: Record<SliceFace, string> = {
  U: 'Top (Up)',
  D: 'Bottom (Down)',
  R: 'Right',
  L: 'Left',
  F: 'Front',
  B: 'Back',
  M: 'Middle vertical slice',
  E: 'Equatorial middle slice',
  S: 'Standing middle slice',
};

const VISUAL_DIR_HINT: Record<SliceFace, { cw: string; ccw: string; half: string }> = {
  U: { cw: 'to the left', ccw: 'to the right', half: 'half turn, 180°' },
  D: { cw: 'to the right', ccw: 'to the left', half: 'half turn, 180°' },
  R: { cw: 'away from you / up', ccw: 'toward you / down', half: 'half turn, 180°' },
  L: { cw: 'toward you / down', ccw: 'away from you / up', half: 'half turn, 180°' },
  F: { cw: 'clockwise', ccw: 'counter-clockwise', half: 'half turn, 180°' },
  B: { cw: 'counter-clockwise from front', ccw: 'clockwise from front', half: 'half turn, 180°' },
  M: { cw: 'downward, same as Left', ccw: 'upward, same as Right', half: 'half turn, 180°' },
  E: { cw: 'to the right, same as Bottom', ccw: 'to the left, same as Top', half: 'half turn, 180°' },
  S: { cw: 'clockwise, same as Front', ccw: 'counter-clockwise, same as Front', half: 'half turn, 180°' },
};

/**
 * Translates any Singmaster move notation into clear, human-friendly instructions.
 */
export function describeMove(notation: MoveNotation): HumanMoveGuide {
  const parsed = parseMove(notation);
  const faceName = FACE_NAMES[parsed.face];
  const hints = VISUAL_DIR_HINT[parsed.face];

  if (parsed.isDouble) {
    return {
      notation,
      faceName,
      directionLabel: '180° half turn',
      degrees: 180,
      instruction: `Rotate the ${faceName} face 180° (two quarter turns).`,
      shortHint: `${faceName} 180°`,
    };
  }

  if (parsed.clockwise) {
    return {
      notation,
      faceName,
      directionLabel: 'Clockwise 90°',
      degrees: 90,
      instruction: `Turn the ${faceName} face clockwise 90° (${hints.cw}).`,
      shortHint: `${faceName} CW`,
    };
  }

  return {
    notation,
    faceName,
    directionLabel: 'Counter-clockwise 90°',
    degrees: 90,
    instruction: `Turn the ${faceName} face counter-clockwise 90° (${hints.ccw}).`,
    shortHint: `${faceName} CCW`,
  };
}
