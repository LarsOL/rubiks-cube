import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { describe, expect, it } from 'vitest';
import sceneSrc from '../components/Scene.tsx?raw';
import { CUBE_SKINS } from '../core/skins';
import { evaluateLiveBenchmark, RENDER_BUDGETS } from './benchmarkBudget';

function countGeometryTriangles(geom: THREE.BufferGeometry): number {
  if (geom.index) return geom.index.count / 3;
  const pos = geom.attributes.position;
  return pos ? pos.count / 3 : 0;
}

describe('3D Render & GPU Budget Guardrails', () => {
  it('keeps total cube mesh triangle count strictly within GPU budget for all skins', () => {
    // Mirrors RubiksCube3D: 1 shared RoundedBoxGeometry (segments=2) x 27 cubies
    const cubieGeom = new RoundedBoxGeometry(0.94, 0.94, 0.94, 2, 0.095);
    const cubieTris = countGeometryTriangles(cubieGeom);
    cubieGeom.dispose();

    for (const skin of CUBE_SKINS) {
      const half = skin.stickerSize / 2;
      const r = Math.min(skin.stickerRadius, half);
      const shape = new THREE.Shape();
      shape.moveTo(-half + r, -half);
      shape.lineTo(half - r, -half);
      shape.quadraticCurveTo(half, -half, half, -half + r);
      shape.lineTo(half, half - r);
      shape.quadraticCurveTo(half, half, half - r, half);
      shape.lineTo(-half + r, half);
      shape.quadraticCurveTo(-half, half, -half, half - r);
      shape.lineTo(-half, -half + r);
      shape.quadraticCurveTo(-half, -half, -half + r, -half);

      const stickerGeom = new THREE.ShapeGeometry(shape, 3);
      const stickerTris = countGeometryTriangles(stickerGeom);
      stickerGeom.dispose();

      const totalCubeTriangles = cubieTris * 27 + stickerTris * 54;
      expect(totalCubeTriangles, `Skin "${skin.id}" total triangles`).toBeLessThanOrEqual(
        RENDER_BUDGETS.maxTriangles
      );
    }
  });

  it('enforces on-demand rendering, baked shadows/environment, and capped DPR in Scene.tsx', () => {
    // Prevent accidental regression back to frameloop="always" (120fps idle laptop heat!)
    expect(sceneSrc).toContain('frameloop="demand"');
    // Prevent accidental regression back to ContactShadows/Environment rendering every frame
    expect(sceneSrc).toMatch(/<Environment[^>]*frames=\{1\}/);
    expect(sceneSrc).toMatch(/<ContactShadows[\s\S]*?frames=\{1\}/);
    // Prevent DPR uncapped at 2+
    expect(sceneSrc).toContain('dpr={[1, 1.5]}');
  });

  it('evaluateLiveBenchmark passes optimized metrics and catches regressions cleanly', () => {
    const optimized = evaluateLiveBenchmark({
      idle: {
        framesRendered: 0,
        avgFps: 0,
        drawCalls: 83,
        triangles: 8870,
        geometries: 8,
        dpr: 1.5,
      },
      active: {
        framesRendered: 147,
        avgFps: 66.7,
        drawCalls: 82,
        triangles: 8858,
        geometries: 8,
        dpr: 1.5,
      },
    });
    expect(optimized.passed).toBe(true);
    expect(optimized.violations).toEqual([]);

    // Baseline unoptimized metrics MUST be flagged as budget violations!
    const baseline = evaluateLiveBenchmark({
      idle: {
        framesRendered: 360,
        avgFps: 120,
        drawCalls: 109,
        triangles: 71174,
        geometries: 34,
        dpr: 2,
      },
      active: {
        framesRendered: 203,
        avgFps: 92.1,
        drawCalls: 109,
        triangles: 71174,
        geometries: 34,
        dpr: 2,
      },
    });
    expect(baseline.passed).toBe(false);
    expect(baseline.violations.length).toBeGreaterThanOrEqual(5);
  });
});
