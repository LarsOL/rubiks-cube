import { ContactShadows, Environment, Lightformer } from '@react-three/drei';
import { Canvas } from '@react-three/fiber';
import React from 'react';
import * as THREE from 'three';
import { useCubeStore } from '../store/useCubeStore';
import { CameraController } from './CameraController';
import { PerfProbe } from './PerfProbe';
import { RubiksCube3D } from './RubiksCube3D';

export const Scene: React.FC = () => {
  const collapsed = useCubeStore((s) => s.solverPanelCollapsed);

  return (
    <div
      className={`relative w-full h-full transition-[padding] duration-300 ease-out ${
        collapsed ? 'pl-0' : 'md:pl-[350px]'
      }`}
      onContextMenu={(e) => e.preventDefault()}
    >
      {/* Subtle studio radial backdrop glow */}
      <div
        className="pointer-events-none fixed inset-0"
        style={{
          background:
            'radial-gradient(circle at 60% 48%, rgba(56, 70, 120, 0.22) 0%, rgba(15, 19, 30, 0.65) 45%, rgba(9, 11, 16, 1) 100%)',
        }}
      />

      {/* Khronos NeutralToneMapping keeps bright colors (Yellow/Orange/Red/White) true to hue */}
      <Canvas
        frameloop="demand"
        dpr={[1, 1.5]}
        camera={{ position: [6.6, 5.2, 7.0], fov: 36, near: 0.1, far: 100 }}
        gl={{
          antialias: true,
          powerPreference: 'low-power',
          toneMapping: THREE.NeutralToneMapping,
          toneMappingExposure: 1.0,
        }}
      >
        {/* Balanced neutral-white omnidirectional lighting so every face stays vivid from 360° */}
        <ambientLight intensity={0.72} color="#ffffff" />
        <hemisphereLight args={['#ffffff', '#f1f5f9', 0.65]} />
        <directionalLight position={[7, 10, 8]} intensity={0.62} color="#ffffff" />
        <directionalLight position={[-7, -10, -8]} intensity={0.56} color="#ffffff" />
        <directionalLight position={[-8, 6, -6]} intensity={0.42} color="#ffffff" />
        <directionalLight position={[8, -6, 6]} intensity={0.42} color="#ffffff" />

        {/* Neutral-white symmetric studio HDRI for crisp obsidian bevel highlights without color cast */}
        <Environment resolution={128} frames={1}>
          <Lightformer
            form="rect"
            intensity={1.5}
            position={[0, 9, 0]}
            scale={[10, 10, 1]}
            rotation={[Math.PI / 2, 0, 0]}
            color="#ffffff"
          />
          <Lightformer
            form="rect"
            intensity={1.3}
            position={[0, -9, 0]}
            scale={[10, 10, 1]}
            rotation={[-Math.PI / 2, 0, 0]}
            color="#ffffff"
          />
          <Lightformer
            form="rect"
            intensity={1.2}
            position={[9, 0, 0]}
            scale={[8, 8, 1]}
            rotation={[0, -Math.PI / 2, 0]}
            color="#ffffff"
          />
          <Lightformer
            form="rect"
            intensity={1.2}
            position={[-9, 0, 0]}
            scale={[8, 8, 1]}
            rotation={[0, Math.PI / 2, 0]}
            color="#ffffff"
          />
          <Lightformer
            form="rect"
            intensity={1.2}
            position={[0, 0, 9]}
            scale={[8, 8, 1]}
            rotation={[0, Math.PI, 0]}
            color="#ffffff"
          />
          <Lightformer
            form="rect"
            intensity={1.2}
            position={[0, 0, -9]}
            scale={[8, 8, 1]}
            rotation={[0, 0, 0]}
            color="#ffffff"
          />
        </Environment>

        <RubiksCube3D />

        {/* Baked once (frames={1}) so it costs zero offscreen blur passes during interaction or idle */}
        <ContactShadows
          frames={1}
          resolution={256}
          position={[0, -2.55, 0]}
          opacity={0.42}
          scale={11}
          blur={2.4}
          far={6}
          color="#020617"
        />

        <CameraController />
        <PerfProbe />
      </Canvas>
    </div>
  );
};
