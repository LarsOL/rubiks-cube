import { CameraPresetId, KeymapMode, MoveNotation, SliceFace } from '../core/types';

export type KeyAction =
  | { type: 'view-move'; move: MoveNotation }
  | { type: 'camera-nudge'; yawDeg: number; pitchDeg: number; rollDeg: number }
  | { type: 'camera-flip' }
  | { type: 'camera-preset'; preset: CameraPresetId }
  | { type: 'camera-focus-move' }
  | { type: 'hint' }
  | { type: 'solver-toggle-play' }
  | { type: 'solver-step-back' }
  | { type: 'solver-step-forward' };

const BEGINNER_FACE_KEYS: Record<string, SliceFace> = {
  u: 'U',
  d: 'D',
  l: 'L',
  r: 'R',
  f: 'F',
  b: 'B',
  m: 'M',
  e: 'E',
  s: 'S',
};

/**
 * Two-handed home-row ergonomic layout (Heise / JPerm virtual cube convention),
 * all applied relative to the user's current 360° camera view!
 */
const ERGONOMIC_MOVE_KEYS: Record<string, MoveNotation> = {
  i: 'R', // Right up
  k: "R'", // Right down
  j: 'U', // Top left (CW)
  f: "U'", // Top right (CCW)
  d: 'L', // Left down (CW)
  e: "L'", // Left up (CCW)
  h: 'F', // Front CW
  g: "F'", // Front CCW
  s: 'D', // Bottom right (CW)
  l: "D'", // Bottom left (CCW)
  o: 'B', // Back CW
  w: "B'", // Back CCW
  m: 'M', // Middle slice down
  u: "M'", // Middle slice up
};

const CAMERA_KEYS: Record<string, CameraPresetId> = {
  '0': 'iso',
  '1': 'iso',
  '2': 'front',
  '3': 'back',
  '4': 'top',
  '5': 'bottom',
  '6': 'left',
  '7': 'right',
  '8': 'upside-down',
};

export function resolveKeyAction(
  event: { key: string; shiftKey: boolean },
  mode: KeymapMode
): KeyAction | null {
  const { key, shiftKey } = event;

  // 360° Look-around camera controls (consistent in both modes)
  if (key === 'ArrowLeft') {
    return shiftKey
      ? { type: 'camera-nudge', yawDeg: 0, pitchDeg: 0, rollDeg: 45 }
      : { type: 'camera-nudge', yawDeg: -45, pitchDeg: 0, rollDeg: 0 };
  }
  if (key === 'ArrowRight') {
    return shiftKey
      ? { type: 'camera-nudge', yawDeg: 0, pitchDeg: 0, rollDeg: -45 }
      : { type: 'camera-nudge', yawDeg: 45, pitchDeg: 0, rollDeg: 0 };
  }
  if (key === 'ArrowUp') {
    return { type: 'camera-nudge', yawDeg: 0, pitchDeg: -45, rollDeg: 0 };
  }
  if (key === 'ArrowDown') {
    return { type: 'camera-nudge', yawDeg: 0, pitchDeg: 45, rollDeg: 0 };
  }

  // Camera angle presets (0-8)
  if (CAMERA_KEYS[key]) {
    return { type: 'camera-preset', preset: CAMERA_KEYS[key] };
  }

  // Solver playback controls
  if (key === ' ') return { type: 'solver-toggle-play' };
  if (key === '[') return { type: 'solver-step-back' };
  if (key === ']') return { type: 'solver-step-forward' };

  const lower = key.toLowerCase();

  // Flip cube 180° upside down
  if (lower === 'v') {
    return { type: 'camera-flip' };
  }

  // Hint shortcut (H or T in beginner mode; T in ergonomic mode where H = Front CW)
  if (lower === 't' || (mode === 'beginner' && lower === 'h')) {
    return { type: 'hint' };
  }

  // Focus camera on active guided move (G in beginner mode; in ergonomic G = F')
  if (mode === 'beginner' && lower === 'g') {
    return { type: 'camera-focus-move' };
  }

  if (mode === 'ergonomic') {
    const ergMove = ERGONOMIC_MOVE_KEYS[lower];
    if (ergMove) {
      return { type: 'view-move', move: ergMove };
    }
    return null;
  }

  // Beginner Visual (View-Relative) face keys
  const face = BEGINNER_FACE_KEYS[lower];
  if (face) {
    const move: MoveNotation = shiftKey ? (`${face}'` as MoveNotation) : face;
    return { type: 'view-move', move };
  }

  return null;
}
