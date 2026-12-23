import { describe, expect, it } from 'vitest';
import { describeMove } from './humanNotation';
import { MoveModifier, MoveNotation, SliceFace } from './types';

const ALL_SLICES: SliceFace[] = ['U', 'D', 'R', 'L', 'F', 'B', 'M', 'E', 'S'];
const ALL_MODS: MoveModifier[] = ['', "'", '2'];

describe('humanNotation (describeMove)', () => {
  it('translates all 27 Singmaster notations into complete human instructions', () => {
    for (const slice of ALL_SLICES) {
      for (const mod of ALL_MODS) {
        const notation = `${slice}${mod}` as MoveNotation;
        const guide = describeMove(notation);

        expect(guide.notation).toBe(notation);
        expect(guide.faceName.length).toBeGreaterThan(0);
        expect(guide.directionLabel.length).toBeGreaterThan(0);
        expect(guide.instruction.length).toBeGreaterThan(10);
        expect(guide.shortHint.length).toBeGreaterThan(0);

        if (mod === '2') {
          expect(guide.degrees).toBe(180);
          expect(guide.directionLabel).toContain('180°');
          expect(guide.shortHint).toContain('180°');
        } else if (mod === "'") {
          expect(guide.degrees).toBe(90);
          expect(guide.directionLabel).toContain('Counter-clockwise');
          expect(guide.shortHint).toContain('CCW');
        } else {
          expect(guide.degrees).toBe(90);
          expect(guide.directionLabel).toContain('Clockwise');
          expect(guide.shortHint).toContain('CW');
        }
      }
    }
  });

  it('produces intuitive face-specific hints for common outer moves', () => {
    expect(describeMove('U').instruction).toContain('Top (Up)');
    expect(describeMove("R'").instruction).toContain('Right');
    expect(describeMove('F2').instruction).toContain('180°');
  });
});
