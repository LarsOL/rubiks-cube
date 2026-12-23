import { describe, expect, it } from 'vitest';
import { resolveKeyAction } from './keymap';

describe('keymap (intuitive beginner & ergonomic shortcuts)', () => {
  it('maps arrow keys to 360° look-around camera nudges and Shift+Arrows to roll', () => {
    expect(resolveKeyAction({ key: 'ArrowLeft', shiftKey: false }, 'beginner')).toEqual({
      type: 'camera-nudge',
      yawDeg: -45,
      pitchDeg: 0,
      rollDeg: 0,
    });
    expect(resolveKeyAction({ key: 'ArrowRight', shiftKey: false }, 'beginner')).toEqual({
      type: 'camera-nudge',
      yawDeg: 45,
      pitchDeg: 0,
      rollDeg: 0,
    });
    expect(resolveKeyAction({ key: 'ArrowUp', shiftKey: false }, 'beginner')).toEqual({
      type: 'camera-nudge',
      yawDeg: 0,
      pitchDeg: -45,
      rollDeg: 0,
    });
    expect(resolveKeyAction({ key: 'ArrowDown', shiftKey: false }, 'beginner')).toEqual({
      type: 'camera-nudge',
      yawDeg: 0,
      pitchDeg: 45,
      rollDeg: 0,
    });
    expect(resolveKeyAction({ key: 'ArrowLeft', shiftKey: true }, 'beginner')).toEqual({
      type: 'camera-nudge',
      yawDeg: 0,
      pitchDeg: 0,
      rollDeg: 45,
    });
    expect(resolveKeyAction({ key: 'v', shiftKey: false }, 'beginner')).toEqual({
      type: 'camera-flip',
    });
  });

  it('maps Beginner Visual mode face keys as view-relative moves with Shift for CCW', () => {
    expect(resolveKeyAction({ key: 'r', shiftKey: false }, 'beginner')).toEqual({
      type: 'view-move',
      move: 'R',
    });
    expect(resolveKeyAction({ key: 'R', shiftKey: true }, 'beginner')).toEqual({
      type: 'view-move',
      move: "R'",
    });
    expect(resolveKeyAction({ key: 'u', shiftKey: false }, 'beginner')).toEqual({
      type: 'view-move',
      move: 'U',
    });
    expect(resolveKeyAction({ key: 'h', shiftKey: false }, 'beginner')).toEqual({
      type: 'hint',
    });
  });

  it('maps Two-Handed Ergonomic mode home-row finger flicks without needing Shift', () => {
    // Classic sexy move R U R' U' = I J K F
    expect(resolveKeyAction({ key: 'i', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: 'R',
    });
    expect(resolveKeyAction({ key: 'j', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: 'U',
    });
    expect(resolveKeyAction({ key: 'k', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: "R'",
    });
    expect(resolveKeyAction({ key: 'f', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: "U'",
    });
    // Left, Front, Down, Back pairs
    expect(resolveKeyAction({ key: 'd', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: 'L',
    });
    expect(resolveKeyAction({ key: 'e', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: "L'",
    });
    expect(resolveKeyAction({ key: 'h', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: 'F',
    });
    expect(resolveKeyAction({ key: 'g', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'view-move',
      move: "F'",
    });
    expect(resolveKeyAction({ key: 't', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'hint',
    });
  });

  it('maps camera presets (0-8) and solver stepping ([ / ]) consistently in both modes', () => {
    expect(resolveKeyAction({ key: '0', shiftKey: false }, 'beginner')).toEqual({
      type: 'camera-preset',
      preset: 'iso',
    });
    expect(resolveKeyAction({ key: '8', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'camera-preset',
      preset: 'upside-down',
    });
    expect(resolveKeyAction({ key: '[', shiftKey: false }, 'beginner')).toEqual({
      type: 'solver-step-back',
    });
    expect(resolveKeyAction({ key: ']', shiftKey: false }, 'ergonomic')).toEqual({
      type: 'solver-step-forward',
    });
  });
});
