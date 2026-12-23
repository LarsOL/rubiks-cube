import { describe, expect, it } from 'vitest';
import { parseMove } from '../core/cubeEngine';
import { Face, MoveNotation, SliceFace } from '../core/types';
import { computeFocusPoseForMove, computeSliceGuidanceSpec } from './turnGuidance';

const FACE_NORMALS: Record<Face, [number, number, number]> = {
  U: [0, 1, 0],
  D: [0, -1, 0],
  R: [1, 0, 0],
  L: [-1, 0, 0],
  F: [0, 0, 1],
  B: [0, 0, -1],
};

describe('turnGuidance (tactile unlatch, white ribbon arrows & Focus Move poses)', () => {
  it('computes clean outward physical unlatch offset and subtle anticipation angle', () => {
    const rSpec = computeSliceGuidanceSpec(parseMove('R'));
    expect(rSpec.unlatchOffset).toEqual([0.095, 0, 0]);
    expect(Math.sign(rSpec.anticipationRad)).toBe(Math.sign(parseMove('R').quarterTurns));
    expect(Math.abs(rSpec.anticipationRad)).toBeGreaterThan(0.03);
    expect(Math.abs(rSpec.anticipationRad)).toBeLessThan(0.12);

    const bSpec = computeSliceGuidanceSpec(parseMove('B'));
    expect(bSpec.unlatchOffset).toEqual([0, 0, -0.095]);

    const mSpec = computeSliceGuidanceSpec(parseMove('M'));
    expect(mSpec.unlatchOffset).toEqual([0, 0, 0]);
    expect(mSpec.middleSplitGap).toBeGreaterThan(0.03);
  });

  it('places 2 minimal frosted-white curved ribbon arrows cleanly outside the cube silhouette', () => {
    const moves: MoveNotation[] = ['B', "D'", 'L2', 'R', 'U', 'M'];
    for (const m of moves) {
      const spec = computeSliceGuidanceSpec(parseMove(m));
      // Must exceed the cube corner diagonal (~2.09) so ribbons never clip into corner cubies
      expect(spec.perimeterRadius).toBeGreaterThanOrEqual(2.18);
      expect(spec.arrowStartAngles).toHaveLength(2);
      // Two opposing ribbons (~PI apart) keep the view airy while always visible from 360°
      const sep = Math.abs(spec.arrowStartAngles[1] - spec.arrowStartAngles[0]);
      expect(sep).toBeCloseTo(Math.PI, 4);
    }
  });

  it('matches Three.js right-hand rotation sign for CW vs CCW and flags 180° double turns', () => {
    const cw = computeSliceGuidanceSpec(parseMove('F'));
    const ccw = computeSliceGuidanceSpec(parseMove("F'"));
    const dbl = computeSliceGuidanceSpec(parseMove('F2'));

    expect(Math.sign(cw.sweepAngle)).toBe(Math.sign(parseMove('F').quarterTurns));
    expect(Math.sign(ccw.sweepAngle)).toBe(-Math.sign(cw.sweepAngle));
    expect(dbl.isDouble).toBe(true);
    expect(cw.isDouble).toBe(false);
  });

  it('computes a 3/4 studio Focus Move camera pose facing every outer face squarely', () => {
    const outer: Face[] = ['U', 'D', 'R', 'L', 'F', 'B'];
    for (const face of outer) {
      const pose = computeFocusPoseForMove(parseMove(face));
      const [px, py, pz] = pose.position;
      const dist = Math.hypot(px, py, pz);
      expect(dist).toBeGreaterThan(9);
      expect(dist).toBeLessThan(12);

      // Dot product with face outward normal must be strongly positive (> 0.7) so face is prominent
      const [nx, ny, nz] = FACE_NORMALS[face];
      const cosAngle = (px * nx + py * ny + pz * nz) / dist;
      expect(cosAngle, `Focus pose for ${face}`).toBeGreaterThan(0.7);
    }

    const middles: SliceFace[] = ['M', 'E', 'S'];
    for (const slice of middles) {
      const pose = computeFocusPoseForMove(parseMove(slice));
      const dist = Math.hypot(...pose.position);
      expect(dist).toBeGreaterThan(9);
      expect(dist).toBeLessThan(12);
    }
  });
});
