import { useFrame, useThree } from '@react-three/fiber';
import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { getViewRelativeFaces } from '../core/viewMapping';
import { CAMERA_PRESETS, useCubeStore } from '../store/useCubeStore';
import { createFramePacer } from '../utils/framePacer';

const PRESET_DURATION = 0.48; // seconds
const NUDGE_DURATION = 0.28; // seconds
const ROTATE_SPEED = 0.0068; // radians per pixel
const MIN_DISTANCE = 5.2;
const MAX_DISTANCE = 15.0;
const DAMPING_RATE = 11.5;

function easeOutExpo(t: number): number {
  return t >= 1 ? 1 : 1 - Math.pow(2, -10 * t);
}

function orientationFromPreset(
  posArr: [number, number, number],
  upArr: [number, number, number] = [0, 1, 0]
): { quat: THREE.Quaternion; distance: number } {
  const pos = new THREE.Vector3(...posArr);
  const distance = pos.length();
  const up = new THREE.Vector3(...upArr).normalize();
  const origin = new THREE.Vector3(0, 0, 0);
  const mat = new THREE.Matrix4().lookAt(pos, origin, up);
  const quat = new THREE.Quaternion().setFromRotationMatrix(mat).normalize();
  return { quat, distance };
}

export const CameraController: React.FC = () => {
  const { camera, gl, invalidate } = useThree();

  const cameraPreset = useCubeStore((s) => s.cameraPreset);
  const transitionNonce = useCubeStore((s) => s.cameraTransitionNonce);
  const cameraNudge = useCubeStore((s) => s.cameraNudge);
  const cameraCustomTarget = useCubeStore((s) => s.cameraCustomTarget);
  const setCameraViewFaces = useCubeStore((s) => s.setCameraViewFaces);

  const initialPose = useRef(orientationFromPreset([6.6, 5.2, 7.0], [0, 1, 0]));
  const orientationRef = useRef(initialPose.current.quat.clone());
  const distanceRef = useRef(initialPose.current.distance);
  const targetDistanceRef = useRef(initialPose.current.distance);

  const velocityRef = useRef({ yaw: 0, pitch: 0 });
  const isDraggingRef = useRef(false);
  const lastPointerRef = useRef({ x: 0, y: 0 });
  const pacerRef = useRef<ReturnType<typeof createFramePacer> | null>(null);

  const slerpRef = useRef<{
    active: boolean;
    elapsed: number;
    duration: number;
    fromQuat: THREE.Quaternion;
    toQuat: THREE.Quaternion;
    fromDist: number;
    toDist: number;
  }>({
    active: false,
    elapsed: 0,
    duration: PRESET_DURATION,
    fromQuat: new THREE.Quaternion(),
    toQuat: new THREE.Quaternion(),
    fromDist: initialPose.current.distance,
    toDist: initialPose.current.distance,
  });

  const applyCameraTransform = () => {
    const q = orientationRef.current;
    const dist = distanceRef.current;

    const pos = new THREE.Vector3(0, 0, dist).applyQuaternion(q);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(q);

    camera.position.copy(pos);
    camera.up.copy(up);
    camera.quaternion.copy(q);
    camera.updateMatrixWorld();

    setCameraViewFaces(
      getViewRelativeFaces([pos.x, pos.y, pos.z], [up.x, up.y, up.z])
    );
  };

  // Initialize pacer and initial camera pose
  useEffect(() => {
    pacerRef.current = createFramePacer(invalidate);
    applyCameraTransform();
    invalidate();
    return () => {
      pacerRef.current?.cancel();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [invalidate]);

  // Preset angle transitions (including Top, Bottom, Back, Upside Down)
  useEffect(() => {
    if (transitionNonce === 0) return;
    const preset = CAMERA_PRESETS.find((p) => p.id === cameraPreset);
    if (!preset) return;

    const target = orientationFromPreset(preset.position, preset.up);
    velocityRef.current = { yaw: 0, pitch: 0 };
    targetDistanceRef.current = target.distance;

    slerpRef.current = {
      active: true,
      elapsed: 0,
      duration: PRESET_DURATION,
      fromQuat: orientationRef.current.clone(),
      toQuat: target.quat,
      fromDist: distanceRef.current,
      toDist: target.distance,
    };
    pacerRef.current?.request();
  }, [cameraPreset, transitionNonce]);

  // Smooth Focus Move camera framing for active Hint or Solver slice
  useEffect(() => {
    if (!cameraCustomTarget) return;
    const target = orientationFromPreset(cameraCustomTarget.position, cameraCustomTarget.up);
    velocityRef.current = { yaw: 0, pitch: 0 };
    targetDistanceRef.current = target.distance;

    slerpRef.current = {
      active: true,
      elapsed: 0,
      duration: PRESET_DURATION,
      fromQuat: orientationRef.current.clone(),
      toQuat: target.quat,
      fromDist: distanceRef.current,
      toDist: target.distance,
    };
    pacerRef.current?.request();
  }, [cameraCustomTarget]);

  // Keyboard look-around nudges (Arrow keys 45°, Shift+Arrow roll, V flip 180°)
  useEffect(() => {
    if (!cameraNudge) return;

    const baseQuat = slerpRef.current.active
      ? slerpRef.current.toQuat.clone()
      : orientationRef.current.clone();

    const localUp = new THREE.Vector3(0, 1, 0).applyQuaternion(baseQuat);
    const localRight = new THREE.Vector3(1, 0, 0).applyQuaternion(baseQuat);
    const localForward = new THREE.Vector3(0, 0, 1).applyQuaternion(baseQuat);

    const delta = new THREE.Quaternion();
    if (cameraNudge.yawDeg !== 0) {
      delta.premultiply(
        new THREE.Quaternion().setFromAxisAngle(
          localUp,
          THREE.MathUtils.degToRad(cameraNudge.yawDeg)
        )
      );
    }
    if (cameraNudge.pitchDeg !== 0) {
      delta.premultiply(
        new THREE.Quaternion().setFromAxisAngle(
          localRight,
          THREE.MathUtils.degToRad(cameraNudge.pitchDeg)
        )
      );
    }
    if (cameraNudge.rollDeg !== 0) {
      delta.premultiply(
        new THREE.Quaternion().setFromAxisAngle(
          localForward,
          THREE.MathUtils.degToRad(cameraNudge.rollDeg)
        )
      );
    }

    const toQuat = baseQuat.clone().premultiply(delta).normalize();
    velocityRef.current = { yaw: 0, pitch: 0 };

    slerpRef.current = {
      active: true,
      elapsed: 0,
      duration: Math.abs(cameraNudge.rollDeg) >= 180 ? PRESET_DURATION : NUDGE_DURATION,
      fromQuat: orientationRef.current.clone(),
      toQuat,
      fromDist: distanceRef.current,
      toDist: targetDistanceRef.current,
    };
    pacerRef.current?.request();
  }, [cameraNudge]);

  // Right-click 360° unconstrained trackball orbit + wheel zoom
  useEffect(() => {
    const dom = gl.domElement;

    const rotateByDelta = (dx: number, dy: number) => {
      const q = orientationRef.current;
      const localUp = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
      const localRight = new THREE.Vector3(1, 0, 0).applyQuaternion(q);

      const qYaw = new THREE.Quaternion().setFromAxisAngle(localUp, -dx * ROTATE_SPEED);
      const qPitch = new THREE.Quaternion().setFromAxisAngle(localRight, -dy * ROTATE_SPEED);

      q.premultiply(qYaw).premultiply(qPitch).normalize();
    };

    const onPointerDown = (e: PointerEvent) => {
      // Right click (button 2) or Middle click (button 1) orbits freely in 360°
      if (e.button !== 2 && e.button !== 1) return;
      e.preventDefault();
      isDraggingRef.current = true;
      slerpRef.current.active = false;
      velocityRef.current = { yaw: 0, pitch: 0 };
      lastPointerRef.current = { x: e.clientX, y: e.clientY };
      document.body.style.cursor = 'grabbing';
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!isDraggingRef.current) return;
      const dx = e.clientX - lastPointerRef.current.x;
      const dy = e.clientY - lastPointerRef.current.y;
      lastPointerRef.current = { x: e.clientX, y: e.clientY };

      rotateByDelta(dx, dy);
      velocityRef.current = {
        yaw: -dx * ROTATE_SPEED * 18,
        pitch: -dy * ROTATE_SPEED * 18,
      };
      applyCameraTransform();
      pacerRef.current?.request();
    };

    const onPointerUp = () => {
      if (!isDraggingRef.current) return;
      isDraggingRef.current = false;
      document.body.style.cursor = 'default';
      if (
        Math.abs(velocityRef.current.yaw) > 0.01 ||
        Math.abs(velocityRef.current.pitch) > 0.01
      ) {
        pacerRef.current?.request();
      }
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      slerpRef.current.active = false;
      const zoomFactor = 1 + Math.sign(e.deltaY) * Math.min(0.14, Math.abs(e.deltaY) * 0.0012);
      targetDistanceRef.current = THREE.MathUtils.clamp(
        targetDistanceRef.current * zoomFactor,
        MIN_DISTANCE,
        MAX_DISTANCE
      );
      pacerRef.current?.request();
    };

    dom.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    window.addEventListener('pointercancel', onPointerUp);
    dom.addEventListener('wheel', onWheel, { passive: false });

    return () => {
      dom.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      window.removeEventListener('pointercancel', onPointerUp);
      dom.removeEventListener('wheel', onWheel);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gl]);

  // Demand-driven per-frame update: stops completely when settled (0 idle FPS!)
  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    let needsMoreFrames = false;

    // 1. Preset / keyboard SLERP animation
    const slerp = slerpRef.current;
    if (slerp.active) {
      slerp.elapsed += dt;
      const t = Math.min(1, slerp.elapsed / slerp.duration);
      const k = easeOutExpo(t);

      orientationRef.current.slerpQuaternions(slerp.fromQuat, slerp.toQuat, k).normalize();
      distanceRef.current = THREE.MathUtils.lerp(slerp.fromDist, slerp.toDist, k);

      if (t >= 1) {
        slerp.active = false;
      } else {
        needsMoreFrames = true;
      }
      applyCameraTransform();
    } else {
      // 2. Momentum inertia after right-click orbit release
      const vel = velocityRef.current;
      if (!isDraggingRef.current && (Math.abs(vel.yaw) > 0.002 || Math.abs(vel.pitch) > 0.002)) {
        const q = orientationRef.current;
        const localUp = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
        const localRight = new THREE.Vector3(1, 0, 0).applyQuaternion(q);

        q.premultiply(new THREE.Quaternion().setFromAxisAngle(localUp, vel.yaw * dt))
          .premultiply(new THREE.Quaternion().setFromAxisAngle(localRight, vel.pitch * dt))
          .normalize();

        const decay = Math.exp(-DAMPING_RATE * dt);
        vel.yaw *= decay;
        vel.pitch *= decay;
        if (Math.abs(vel.yaw) <= 0.002 && Math.abs(vel.pitch) <= 0.002) {
          vel.yaw = 0;
          vel.pitch = 0;
        } else {
          needsMoreFrames = true;
        }
        applyCameraTransform();
      }

      // 3. Smooth wheel zoom damping
      const distDiff = targetDistanceRef.current - distanceRef.current;
      if (Math.abs(distDiff) > 0.004) {
        distanceRef.current += distDiff * (1 - Math.exp(-14 * dt));
        applyCameraTransform();
        needsMoreFrames = true;
      } else if (distDiff !== 0) {
        distanceRef.current = targetDistanceRef.current;
        applyCameraTransform();
      }
    }

    if (needsMoreFrames) {
      pacerRef.current?.request();
    }
  });

  return null;
};
