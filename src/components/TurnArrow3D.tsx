import React, { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { ParsedMove } from '../core/types';
import { computeSliceGuidanceSpec } from './turnGuidance';

interface TurnArrow3DProps {
  move: ParsedMove;
}

/**
 * Builds a sleek flat curved ribbon arrow in the XY plane with a seamlessly integrated
 * tapered arrowhead (no chunky cylinders or wireframe boxes).
 */
function buildCurvedRibbonArrowGeometry(
  radius: number,
  startAngle: number,
  sweepAngle: number,
  ribbonWidth = 0.072,
  headWidth = 0.21,
  headArc = 0.13,
  thickness = 0.022
): THREE.ExtrudeGeometry {
  const dir = sweepAngle >= 0 ? 1 : -1;
  const absSweep = Math.abs(sweepAngle);
  const bodySweep = Math.max(0.08, absSweep - headArc) * dir;
  const bodyEnd = startAngle + bodySweep;
  const tipAngle = startAngle + sweepAngle;

  const rOuter = radius + ribbonWidth / 2;
  const rInner = radius - ribbonWidth / 2;
  const rHeadOuter = radius + headWidth / 2;
  const rHeadInner = radius - headWidth / 2;

  const steps = 16;
  const shape = new THREE.Shape();

  // Start tail (gently tapered width at the very tail for an editorial brushstroke feel)
  const tailHalf = ribbonWidth * 0.34;
  shape.moveTo(
    Math.cos(startAngle) * (radius + tailHalf),
    Math.sin(startAngle) * (radius + tailHalf)
  );

  // Outer arc from startAngle -> bodyEnd
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const a = startAngle + bodySweep * t;
    const halfW = THREE.MathUtils.lerp(tailHalf, ribbonWidth / 2, Math.min(1, t * 2.5));
    shape.lineTo(Math.cos(a) * (radius + halfW), Math.sin(a) * (radius + halfW));
  }

  // Flare out to outer barb of arrowhead -> sharp tip -> inner barb
  shape.lineTo(Math.cos(bodyEnd) * rHeadOuter, Math.sin(bodyEnd) * rHeadOuter);
  shape.lineTo(Math.cos(tipAngle) * radius, Math.sin(tipAngle) * radius);
  shape.lineTo(Math.cos(bodyEnd) * rHeadInner, Math.sin(bodyEnd) * rHeadInner);

  // Inner arc back from bodyEnd -> startAngle
  for (let i = steps; i >= 0; i--) {
    const t = i / steps;
    const a = startAngle + bodySweep * t;
    const halfW = THREE.MathUtils.lerp(tailHalf, ribbonWidth / 2, Math.min(1, t * 2.5));
    shape.lineTo(Math.cos(a) * (radius - halfW), Math.sin(a) * (radius - halfW));
  }
  shape.closePath();

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: false,
    curveSegments: 1,
  });
  // Center extrusion around z = 0
  geom.translate(0, 0, -thickness / 2);

  // Avoid unused var warnings while keeping clear geometric constants
  void rOuter;
  void rInner;

  return geom;
}

/**
 * Builds a sleek floating chevron tip behind the main arrow to indicate a 180° double turn.
 */
function buildDoubleChevronGeometry(
  radius: number,
  angle: number,
  dir: number,
  headWidth = 0.19,
  headArc = 0.095,
  thickness = 0.022
): THREE.ExtrudeGeometry {
  const backAngle = angle - headArc * dir;
  const midBack = angle - headArc * 0.45 * dir;
  const rOuter = radius + headWidth / 2;
  const rInner = radius - headWidth / 2;

  const shape = new THREE.Shape();
  shape.moveTo(Math.cos(angle) * radius, Math.sin(angle) * radius);
  shape.lineTo(Math.cos(backAngle) * rOuter, Math.sin(backAngle) * rOuter);
  shape.lineTo(Math.cos(midBack) * radius, Math.sin(midBack) * radius);
  shape.lineTo(Math.cos(backAngle) * rInner, Math.sin(backAngle) * rInner);
  shape.closePath();

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: false,
  });
  geom.translate(0, 0, -thickness / 2);
  return geom;
}

/**
 * Minimal frosted-white curved ribbon arrows orbiting cleanly outside the unlatched slice.
 * Pure monochrome white never clashes with the cube's 6 primary sticker colors.
 */
export const TurnArrow3D: React.FC<TurnArrow3DProps> = ({ move }) => {
  const spec = useMemo(() => computeSliceGuidanceSpec(move), [move]);
  const dir = spec.sweepAngle >= 0 ? 1 : -1;

  const ribbonGeoms = useMemo(
    () =>
      spec.arrowStartAngles.map((start) =>
        buildCurvedRibbonArrowGeometry(spec.perimeterRadius, start, spec.sweepAngle)
      ),
    [spec]
  );

  const doubleChevronGeoms = useMemo(() => {
    if (!spec.isDouble) return [];
    return spec.arrowStartAngles.map((start) =>
      buildDoubleChevronGeometry(
        spec.perimeterRadius,
        start + spec.sweepAngle + 0.08 * dir,
        dir
      )
    );
  }, [spec, dir]);

  const ribbonMat = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        emissive: '#ffffff',
        emissiveIntensity: 0.72,
        roughness: 0.25,
        metalness: 0.05,
        transparent: true,
        opacity: 0.88,
      }),
    []
  );

  const chevronMat = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: '#e2e8f0',
        emissive: '#ffffff',
        emissiveIntensity: 0.55,
        roughness: 0.25,
        metalness: 0.05,
        transparent: true,
        opacity: 0.65,
      }),
    []
  );

  useEffect(() => {
    return () => {
      ribbonGeoms.forEach((g) => g.dispose());
      doubleChevronGeoms.forEach((g) => g.dispose());
    };
  }, [ribbonGeoms, doubleChevronGeoms]);

  useEffect(() => {
    return () => {
      ribbonMat.dispose();
      chevronMat.dispose();
    };
  }, [ribbonMat, chevronMat]);

  return (
    <group position={spec.position} rotation={spec.rotation} raycast={() => null}>
      {ribbonGeoms.map((geom, idx) => (
        <mesh key={`ribbon-${idx}`} geometry={geom} material={ribbonMat} />
      ))}
      {doubleChevronGeoms.map((geom, idx) => (
        <mesh key={`chev-${idx}`} geometry={geom} material={chevronMat} />
      ))}
    </group>
  );
};
