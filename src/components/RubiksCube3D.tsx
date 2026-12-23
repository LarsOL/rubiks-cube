import { ThreeEvent, useFrame, useThree } from '@react-three/fiber';
import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { axisLayerTurnToMove, parseMove } from '../core/cubeEngine';
import { CubeSkinSpec, getActivePalette, getCubeSkin, TILE_SYMBOLS } from '../core/skins';
import { Axis, Cubie, Face, StickerColor } from '../core/types';
import { useCubeStore } from '../store/useCubeStore';
import { createFramePacer } from '../utils/framePacer';
import { TurnArrow3D } from './TurnArrow3D';
import { computeSliceGuidanceSpec } from './turnGuidance';

const CUBIE_SIZE = 0.94;
const STICKER_OFFSET = CUBIE_SIZE / 2 + 0.005;
const DRAG_THRESHOLD_PX = 22;

const FACE_TRANSFORMS: Record<
  Face,
  { pos: [number, number, number]; rot: [number, number, number]; normal: [number, number, number] }
> = {
  U: { pos: [0, STICKER_OFFSET, 0], rot: [-Math.PI / 2, 0, 0], normal: [0, 1, 0] },
  D: { pos: [0, -STICKER_OFFSET, 0], rot: [Math.PI / 2, 0, 0], normal: [0, -1, 0] },
  R: { pos: [STICKER_OFFSET, 0, 0], rot: [0, Math.PI / 2, 0], normal: [1, 0, 0] },
  L: { pos: [-STICKER_OFFSET, 0, 0], rot: [0, -Math.PI / 2, 0], normal: [-1, 0, 0] },
  F: { pos: [0, 0, STICKER_OFFSET], rot: [0, 0, 0], normal: [0, 0, 1] },
  B: { pos: [0, 0, -STICKER_OFFSET], rot: [0, Math.PI, 0], normal: [0, 0, -1] },
};

/**
 * Build a smooth rounded-square sticker geometry with normalized [0..1] UVs
 * so procedural colorblind geometric symbol textures align dead-center.
 */
function createRoundedStickerGeometry(size: number, radius: number): THREE.ShapeGeometry {
  const half = size / 2;
  const r = Math.min(radius, half);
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

  const geom = new THREE.ShapeGeometry(shape, 3);
  const uv = geom.attributes.uv;
  for (let i = 0; i < uv.count; i++) {
    const u = (uv.getX(i) + half) / size;
    const v = (uv.getY(i) + half) / size;
    uv.setXY(i, u, v);
  }
  uv.needsUpdate = true;
  return geom;
}

/** Draw a crisp geometric symbol onto a 256x256 canvas texture for colorblind accessibility */
function createSymbolTexture(bgHex: string, colorKey: StickerColor): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = bgHex;
  ctx.fillRect(0, 0, 256, 256);

  const { shape, inkHex } = TILE_SYMBOLS[colorKey];
  ctx.strokeStyle = inkHex;
  ctx.fillStyle = inkHex;
  ctx.lineWidth = 18;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const cx = 128;
  const cy = 128;
  const r = 52;

  ctx.beginPath();
  if (shape === 'circle') {
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  } else if (shape === 'triangle') {
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx + r * 0.96, cy + r * 0.8);
    ctx.lineTo(cx - r * 0.96, cy + r * 0.8);
    ctx.closePath();
    ctx.stroke();
  } else if (shape === 'square') {
    ctx.rect(cx - r * 0.82, cy - r * 0.82, r * 1.64, r * 1.64);
    ctx.stroke();
  } else if (shape === 'diamond') {
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx + r, cy);
    ctx.lineTo(cx, cy + r);
    ctx.lineTo(cx - r, cy);
    ctx.closePath();
    ctx.stroke();
  } else if (shape === 'cross') {
    const d = r * 0.78;
    ctx.moveTo(cx - d, cy - d);
    ctx.lineTo(cx + d, cy + d);
    ctx.moveTo(cx + d, cy - d);
    ctx.lineTo(cx - d, cy + d);
    ctx.stroke();
  } else {
    // 5-point star
    const spikes = 5;
    const outerR = r;
    const innerR = r * 0.44;
    for (let i = 0; i < spikes * 2; i++) {
      const rad = i % 2 === 0 ? outerR : innerR;
      const angle = (i * Math.PI) / spikes - Math.PI / 2;
      const x = cx + Math.cos(angle) * rad;
      const y = cy + Math.sin(angle) * rad;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fill();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  texture.needsUpdate = true;
  return texture;
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

interface SharedMaterials {
  bodyNormal: THREE.MeshPhysicalMaterial;
  stickersNormal: Record<StickerColor, THREE.MeshPhysicalMaterial>;
  stickersHover: Record<StickerColor, THREE.MeshPhysicalMaterial>;
  stickersDimmed: Record<StickerColor, THREE.MeshPhysicalMaterial>;
  dispose: () => void;
}

function createSharedMaterials(skin: CubeSkinSpec, colorblindMode: boolean): SharedMaterials {
  const palette = getActivePalette(colorblindMode);
  const textures: THREE.CanvasTexture[] = [];

  // Keep cubie bodies 100% pure untouched obsidian/skin material (never tinted blue/yellow!)
  const bodyNormal = new THREE.MeshPhysicalMaterial({
    color: skin.bodyColor,
    roughness: skin.bodyRoughness,
    metalness: skin.bodyMetalness,
    clearcoat: skin.bodyClearcoat,
    clearcoatRoughness: 0.26,
  });

  const stickersNormal = {} as Record<StickerColor, THREE.MeshPhysicalMaterial>;
  const stickersHover = {} as Record<StickerColor, THREE.MeshPhysicalMaterial>;
  const stickersDimmed = {} as Record<StickerColor, THREE.MeshPhysicalMaterial>;

  for (const colorKey of Object.keys(palette) as StickerColor[]) {
    const hex = palette[colorKey].hex;
    const map = colorblindMode ? createSymbolTexture(hex, colorKey) : null;
    if (map) textures.push(map);

    const matColor = map ? '#ffffff' : hex;
    const emissiveColor = map ? '#ffffff' : hex;

    stickersNormal[colorKey] = new THREE.MeshPhysicalMaterial({
      color: matColor,
      map,
      roughness: 0.46,
      metalness: 0.0,
      clearcoat: 0.16,
      clearcoatRoughness: 0.5,
      envMapIntensity: 0.28,
      emissive: emissiveColor,
      emissiveMap: map,
      emissiveIntensity: 0.24,
    });
    stickersHover[colorKey] = new THREE.MeshPhysicalMaterial({
      color: matColor,
      map,
      roughness: 0.4,
      metalness: 0.0,
      clearcoat: 0.22,
      clearcoatRoughness: 0.42,
      envMapIntensity: 0.32,
      emissive: emissiveColor,
      emissiveMap: map,
      emissiveIntensity: 0.38,
    });
    // Tasteful neutral dimming on non-target cubies so the unlatched slice draws focus naturally
    const dimmedColor = map
      ? '#9ca5b3'
      : new THREE.Color(hex).multiplyScalar(0.66).getStyle();
    stickersDimmed[colorKey] = new THREE.MeshPhysicalMaterial({
      color: dimmedColor,
      map,
      roughness: 0.52,
      metalness: 0.0,
      clearcoat: 0.12,
      clearcoatRoughness: 0.55,
      envMapIntensity: 0.2,
      emissive: dimmedColor,
      emissiveMap: map,
      emissiveIntensity: 0.13,
    });
  }

  return {
    bodyNormal,
    stickersNormal,
    stickersHover,
    stickersDimmed,
    dispose: () => {
      bodyNormal.dispose();
      for (const colorKey of Object.keys(palette) as StickerColor[]) {
        stickersNormal[colorKey].dispose();
        stickersHover[colorKey].dispose();
        stickersDimmed[colorKey].dispose();
      }
      textures.forEach((t) => t.dispose());
    },
  };
}

interface DragState {
  cubiePos: [number, number, number];
  faceNormal: THREE.Vector3;
  worldPoint: THREE.Vector3;
  startX: number;
  startY: number;
  consumed: boolean;
}

interface CubieMeshProps {
  cubie: Cubie;
  cubieStep: number;
  extraOffset?: [number, number, number];
  cubieGeom: RoundedBoxGeometry;
  stickerGeom: THREE.ShapeGeometry;
  materials: SharedMaterials;
  dimmed: boolean;
  hoveredKey: string | null;
  onHoverSticker: (key: string | null) => void;
  onStickerPointerDown: (
    e: ThreeEvent<PointerEvent>,
    cubiePos: [number, number, number],
    face: Face
  ) => void;
}

const CubieMesh: React.FC<CubieMeshProps> = React.memo(
  ({
    cubie,
    cubieStep,
    extraOffset = [0, 0, 0],
    cubieGeom,
    stickerGeom,
    materials,
    dimmed,
    hoveredKey,
    onHoverSticker,
    onStickerPointerDown,
  }) => {
    const [x, y, z] = cubie.position;
    return (
      <group
        position={[
          x * cubieStep + extraOffset[0],
          y * cubieStep + extraOffset[1],
          z * cubieStep + extraOffset[2],
        ]}
      >
        <mesh geometry={cubieGeom} material={materials.bodyNormal} />

        {(Object.entries(cubie.stickers) as [Face, StickerColor][]).map(([face, color]) => {
          const tf = FACE_TRANSFORMS[face];
          const key = `${cubie.id}:${face}`;
          const isHovered = hoveredKey === key;
          const stickerMat = isHovered
            ? materials.stickersHover[color]
            : dimmed
              ? materials.stickersDimmed[color]
              : materials.stickersNormal[color];

          return (
            <mesh
              key={face}
              geometry={stickerGeom}
              material={stickerMat}
              position={tf.pos}
              rotation={tf.rot}
              onPointerOver={(e) => {
                e.stopPropagation();
                onHoverSticker(key);
              }}
              onPointerOut={(e) => {
                e.stopPropagation();
                onHoverSticker(null);
              }}
              onPointerDown={(e) => onStickerPointerDown(e, cubie.position, face)}
            />
          );
        })}
      </group>
    );
  }
);

CubieMesh.displayName = 'CubieMesh';

export const RubiksCube3D: React.FC = () => {
  const cubeState = useCubeStore((s) => s.cubeState);
  const activeMove = useCubeStore((s) => s.activeMove);
  const solution = useCubeStore((s) => s.solution);
  const solutionMoveCursor = useCubeStore((s) => s.solutionMoveCursor);
  const hint = useCubeStore((s) => s.hint);
  const cubeSkinId = useCubeStore((s) => s.cubeSkin);
  const colorblindMode = useCubeStore((s) => s.colorblindMode);
  const completeActiveMove = useCubeStore((s) => s.completeActiveMove);
  const enqueueManualMove = useCubeStore((s) => s.enqueueManualMove);

  const { camera, size, invalidate } = useThree();
  const pivotRef = useRef<THREE.Group>(null);
  const animStartRef = useRef<number>(0);
  const dragRef = useRef<DragState | null>(null);
  const pacerRef = useRef<ReturnType<typeof createFramePacer> | null>(null);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);

  const skin = useMemo(() => getCubeSkin(cubeSkinId), [cubeSkinId]);

  const cubieGeom = useMemo(
    () => new RoundedBoxGeometry(CUBIE_SIZE, CUBIE_SIZE, CUBIE_SIZE, 2, 0.095),
    []
  );
  const stickerGeom = useMemo(
    () => createRoundedStickerGeometry(skin.stickerSize, skin.stickerRadius),
    [skin.stickerSize, skin.stickerRadius]
  );
  const materials = useMemo(
    () => createSharedMaterials(skin, colorblindMode),
    [skin, colorblindMode]
  );

  useEffect(() => {
    pacerRef.current = createFramePacer(invalidate);
    return () => {
      pacerRef.current?.cancel();
    };
  }, [invalidate]);

  useEffect(() => {
    return () => {
      cubieGeom.dispose();
    };
  }, [cubieGeom]);

  useEffect(() => {
    return () => {
      stickerGeom.dispose();
    };
  }, [stickerGeom]);

  useEffect(() => {
    invalidate();
    return () => {
      materials.dispose();
    };
  }, [materials, invalidate]);

  useEffect(() => {
    document.body.style.cursor = hoveredKey ? 'grab' : 'default';
    invalidate();
    return () => {
      document.body.style.cursor = 'default';
    };
  }, [hoveredKey, invalidate]);

  const parsedActive = useMemo(
    () => (activeMove ? parseMove(activeMove.notation) : null),
    [activeMove]
  );

  // Determine highlighted layer + 3D turn arrow for active Solver step OR revealed Hint
  const guidance = useMemo(() => {
    if (activeMove) return null;
    if (solution && solutionMoveCursor < solution.allMoves.length) {
      return {
        parsed: parseMove(solution.allMoves[solutionMoveCursor]),
        variant: 'solver' as const,
        showArrow: true,
      };
    }
    if (hint) {
      return {
        parsed: parseMove(hint.nextMove),
        variant: 'hint' as const,
        // Only reveal directional arrow once user reveals the move (Tier 1 stays spoiler-free!)
        showArrow: hint.moveRevealed,
      };
    }
    return null;
  }, [solution, solutionMoveCursor, hint, activeMove]);

  useEffect(() => {
    if (!activeMove) {
      pacerRef.current?.request();
    }
  }, [cubeState, guidance, activeMove, skin]);

  useLayoutEffect(() => {
    animStartRef.current = performance.now();
    if (pivotRef.current) {
      pivotRef.current.rotation.set(0, 0, 0);
    }
    pacerRef.current?.request();
  }, [activeMove, cubeState]);

  useFrame(() => {
    if (!activeMove || !parsedActive || !pivotRef.current) return;

    const elapsed = performance.now() - animStartRef.current;
    const rawT = Math.min(1, elapsed / Math.max(16, activeMove.durationMs));
    const easedT = easeInOutCubic(rawT);
    const targetAngle = parsedActive.quarterTurns * (Math.PI / 2);

    pivotRef.current.rotation.set(
      parsedActive.axis === 'x' ? targetAngle * easedT : 0,
      parsedActive.axis === 'y' ? targetAngle * easedT : 0,
      parsedActive.axis === 'z' ? targetAngle * easedT : 0
    );

    if (rawT >= 1) {
      completeActiveMove();
    } else {
      pacerRef.current?.request();
    }
  });

  useEffect(() => {
    const projectToScreen = (worldVec: THREE.Vector3): THREE.Vector2 => {
      const v = worldVec.clone().project(camera);
      return new THREE.Vector2(((v.x + 1) / 2) * size.width, ((-v.y + 1) / 2) * size.height);
    };

    const handlePointerMove = (e: PointerEvent) => {
      const drag = dragRef.current;
      if (!drag || drag.consumed) return;

      const dx = e.clientX - drag.startX;
      const dy = e.clientY - drag.startY;
      const dist = Math.hypot(dx, dy);
      if (dist < DRAG_THRESHOLD_PX) return;

      const drag2D = new THREE.Vector2(dx, dy).normalize();
      const n = drag.faceNormal;

      const tangents: THREE.Vector3[] = [];
      const axes = [
        new THREE.Vector3(1, 0, 0),
        new THREE.Vector3(0, 1, 0),
        new THREE.Vector3(0, 0, 1),
      ];
      for (const a of axes) {
        if (Math.abs(a.dot(n)) < 0.5) {
          tangents.push(a);
        }
      }

      const originScreen = projectToScreen(drag.worldPoint);
      let bestTangent = tangents[0];
      let bestDot = 0;

      for (const t of tangents) {
        const tipScreen = projectToScreen(drag.worldPoint.clone().add(t));
        const screenDir = tipScreen.sub(originScreen);
        if (screenDir.lengthSq() < 1e-6) continue;
        screenDir.normalize();
        const dot = drag2D.dot(screenDir);
        if (Math.abs(dot) > Math.abs(bestDot)) {
          bestDot = dot;
          bestTangent = t;
        }
      }

      if (Math.abs(bestDot) < 0.15) return;

      const dragDir3D = bestTangent.clone().multiplyScalar(bestDot > 0 ? 1 : -1);
      const rotVec = new THREE.Vector3().crossVectors(n, dragDir3D);

      let rotAxis: Axis = 'x';
      let rotSign: 1 | -1 = 1;
      if (Math.abs(rotVec.x) > 0.5) {
        rotAxis = 'x';
        rotSign = rotVec.x > 0 ? 1 : -1;
      } else if (Math.abs(rotVec.y) > 0.5) {
        rotAxis = 'y';
        rotSign = rotVec.y > 0 ? 1 : -1;
      } else {
        rotAxis = 'z';
        rotSign = rotVec.z > 0 ? 1 : -1;
      }

      const axisIdx = rotAxis === 'x' ? 0 : rotAxis === 'y' ? 1 : 2;
      const layer = drag.cubiePos[axisIdx] as -1 | 0 | 1;
      const move = axisLayerTurnToMove(rotAxis, layer, rotSign);

      drag.consumed = true;
      document.body.style.cursor = 'grabbing';
      enqueueManualMove(move);
    };

    const handlePointerUp = () => {
      if (dragRef.current) {
        dragRef.current = null;
        document.body.style.cursor = hoveredKey ? 'grab' : 'default';
      }
    };

    window.addEventListener('pointermove', handlePointerMove);
    window.addEventListener('pointerup', handlePointerUp);
    window.addEventListener('pointercancel', handlePointerUp);
    return () => {
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerup', handlePointerUp);
      window.removeEventListener('pointercancel', handlePointerUp);
    };
  }, [camera, size, enqueueManualMove, hoveredKey]);

  const handleStickerPointerDown = (
    e: ThreeEvent<PointerEvent>,
    cubiePos: [number, number, number],
    face: Face
  ) => {
    if (e.button !== 0) return;
    e.stopPropagation();

    const tf = FACE_TRANSFORMS[face];
    dragRef.current = {
      cubiePos,
      faceNormal: new THREE.Vector3(...tf.normal),
      worldPoint: e.point.clone(),
      startX: e.nativeEvent.clientX,
      startY: e.nativeEvent.clientY,
      consumed: false,
    };
  };

  const { turningCubies, staticCubies } = useMemo(() => {
    if (!parsedActive) {
      return { turningCubies: [] as Cubie[], staticCubies: cubeState.cubies };
    }
    const axisIdx = parsedActive.axis === 'x' ? 0 : parsedActive.axis === 'y' ? 1 : 2;
    const turning: Cubie[] = [];
    const rest: Cubie[] = [];
    for (const c of cubeState.cubies) {
      if (c.position[axisIdx] === parsedActive.layer) {
        turning.push(c);
      } else {
        rest.push(c);
      }
    }
    return { turningCubies: turning, staticCubies: rest };
  }, [cubeState.cubies, parsedActive]);

  const guidanceSpec = useMemo(
    () => (guidance ? computeSliceGuidanceSpec(guidance.parsed) : null),
    [guidance]
  );

  // Partition static cubies into guided (unlatched target slice) vs non-target rest
  const { guidedCubies, restStaticCubies } = useMemo(() => {
    if (!guidance || parsedActive) {
      return { guidedCubies: [] as Cubie[], restStaticCubies: staticCubies };
    }
    const axisIdx = guidance.parsed.axis === 'x' ? 0 : guidance.parsed.axis === 'y' ? 1 : 2;
    const target: Cubie[] = [];
    const rest: Cubie[] = [];
    for (const c of staticCubies) {
      if (c.position[axisIdx] === guidance.parsed.layer) {
        target.push(c);
      } else {
        rest.push(c);
      }
    }
    return { guidedCubies: target, restStaticCubies: rest };
  }, [staticCubies, guidance, parsedActive]);

  const guidedRotation: [number, number, number] = useMemo(() => {
    if (!guidance || !guidanceSpec || !guidance.showArrow) return [0, 0, 0];
    const angle = guidanceSpec.anticipationRad;
    return [
      guidance.parsed.axis === 'x' ? angle : 0,
      guidance.parsed.axis === 'y' ? angle : 0,
      guidance.parsed.axis === 'z' ? angle : 0,
    ];
  }, [guidance, guidanceSpec]);

  const getMiddleSplitOffset = (cubie: Cubie): [number, number, number] => {
    if (!guidance || !guidanceSpec || guidanceSpec.middleSplitGap === 0) return [0, 0, 0];
    const axisIdx = guidance.parsed.axis === 'x' ? 0 : guidance.parsed.axis === 'y' ? 1 : 2;
    const delta = cubie.position[axisIdx] * guidanceSpec.middleSplitGap;
    return [
      guidance.parsed.axis === 'x' ? delta : 0,
      guidance.parsed.axis === 'y' ? delta : 0,
      guidance.parsed.axis === 'z' ? delta : 0,
    ];
  };

  return (
    <group>
      {/* Non-target static cubies (gently subdued when a guided slice is unlatched) */}
      <group>
        {restStaticCubies.map((cubie) => (
          <CubieMesh
            key={cubie.id}
            cubie={cubie}
            cubieStep={skin.cubieGap}
            extraOffset={getMiddleSplitOffset(cubie)}
            cubieGeom={cubieGeom}
            stickerGeom={stickerGeom}
            materials={materials}
            dimmed={guidance !== null && !parsedActive}
            hoveredKey={hoveredKey}
            onHoverSticker={setHoveredKey}
            onStickerPointerDown={handleStickerPointerDown}
          />
        ))}
      </group>

      {/* Tactile unlatched target slice (pure obsidian + subtle physical separation & 4° anticipation) */}
      {guidedCubies.length > 0 && guidanceSpec && (
        <group position={guidanceSpec.unlatchOffset} rotation={guidedRotation}>
          {guidedCubies.map((cubie) => (
            <CubieMesh
              key={cubie.id}
              cubie={cubie}
              cubieStep={skin.cubieGap}
              cubieGeom={cubieGeom}
              stickerGeom={stickerGeom}
              materials={materials}
              dimmed={false}
              hoveredKey={hoveredKey}
              onHoverSticker={setHoveredKey}
              onStickerPointerDown={handleStickerPointerDown}
            />
          ))}
        </group>
      )}

      {/* Actively rotating slice */}
      <group ref={pivotRef}>
        {turningCubies.map((cubie) => (
          <CubieMesh
            key={cubie.id}
            cubie={cubie}
            cubieStep={skin.cubieGap}
            cubieGeom={cubieGeom}
            stickerGeom={stickerGeom}
            materials={materials}
            dimmed={false}
            hoveredKey={hoveredKey}
            onHoverSticker={setHoveredKey}
            onStickerPointerDown={handleStickerPointerDown}
          />
        ))}
      </group>

      {/* Minimal frosted-white curved ribbon arrows (only when direction is revealed) */}
      {guidance && guidance.showArrow && <TurnArrow3D move={guidance.parsed} />}
    </group>
  );
};
