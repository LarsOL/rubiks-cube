import { Grid2x2, X } from 'lucide-react';
import React from 'react';
import { getStickerAt } from '../core/cubeEngine';
import { getActivePalette, TILE_SYMBOLS } from '../core/skins';
import { CameraPresetId, CubeState, Face } from '../core/types';
import { useCubeStore } from '../store/useCubeStore';

interface FaceGridSpec {
  face: Face;
  label: string;
  preset: CameraPresetId;
  positions: [number, number, number][];
}

function buildFacePositions(): Record<Face, [number, number, number][]> {
  const u: [number, number, number][] = [];
  for (const z of [-1, 0, 1]) for (const x of [-1, 0, 1]) u.push([x, 1, z]);

  const l: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const z of [-1, 0, 1]) l.push([-1, y, z]);

  const f: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const x of [-1, 0, 1]) f.push([x, y, 1]);

  const r: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const z of [1, 0, -1]) r.push([1, y, z]);

  const b: [number, number, number][] = [];
  for (const y of [1, 0, -1]) for (const x of [1, 0, -1]) b.push([x, y, -1]);

  const d: [number, number, number][] = [];
  for (const z of [1, 0, -1]) for (const x of [-1, 0, 1]) d.push([x, -1, z]);

  return { U: u, L: l, F: f, R: r, B: b, D: d };
}

const FACE_POSITIONS = buildFacePositions();

const FACE_SPECS: Record<Face, FaceGridSpec> = {
  U: { face: 'U', label: 'U', preset: 'top', positions: FACE_POSITIONS.U },
  L: { face: 'L', label: 'L', preset: 'left', positions: FACE_POSITIONS.L },
  F: { face: 'F', label: 'F', preset: 'front', positions: FACE_POSITIONS.F },
  R: { face: 'R', label: 'R', preset: 'right', positions: FACE_POSITIONS.R },
  B: { face: 'B', label: 'B', preset: 'back', positions: FACE_POSITIONS.B },
  D: { face: 'D', label: 'D', preset: 'bottom', positions: FACE_POSITIONS.D },
};

const MiniFace: React.FC<{
  spec: FaceGridSpec;
  cubeState: CubeState;
  colorblindMode: boolean;
  onSelectFace: (preset: CameraPresetId) => void;
}> = ({ spec, cubeState, colorblindMode, onSelectFace }) => {
  const palette = getActivePalette(colorblindMode);
  return (
    <button
      type="button"
      onClick={() => onSelectFace(spec.preset)}
      className="group relative grid grid-cols-3 gap-[2px] rounded-md bg-zinc-900/90 p-[3px] ring-1 ring-white/10 transition hover:ring-indigo-400/70 cursor-pointer"
      title={`Focus ${spec.label} face`}
    >
      {spec.positions.map((pos, idx) => {
        const colorKey = getStickerAt(cubeState, pos, spec.face);
        const color = palette[colorKey];
        const sym = TILE_SYMBOLS[colorKey];
        return (
          <span
            key={idx}
            className="flex h-3 w-3 items-center justify-center rounded-[2px] text-[7px] font-bold leading-none"
            style={{
              backgroundColor: color.hex,
              color: sym.inkHex,
            }}
          >
            {colorblindMode ? sym.symbol : ''}
          </span>
        );
      })}
      <span className="pointer-events-none absolute -top-1.5 -left-1 rounded bg-zinc-950/90 px-1 font-mono text-[8px] font-bold text-zinc-300 opacity-0 ring-1 ring-white/15 transition group-hover:opacity-100">
        {spec.label}
      </span>
    </button>
  );
};

export const CubeNet2D: React.FC = () => {
  const showNetMap = useCubeStore((s) => s.showNetMap);
  const cubeState = useCubeStore((s) => s.cubeState);
  const colorblindMode = useCubeStore((s) => s.colorblindMode);
  const toggleNetMap = useCubeStore((s) => s.toggleNetMap);
  const selectCameraPreset = useCubeStore((s) => s.selectCameraPreset);

  if (!showNetMap) return null;

  return (
    <section
      aria-label="2D unfolded cube net mini-map"
      className="fixed top-20 right-5 z-20 rounded-2xl border border-white/10 bg-zinc-950/80 p-2.5 backdrop-blur-xl shadow-2xl shadow-black/50"
    >
      <div className="mb-2 flex items-center justify-between gap-4">
        <div className="flex items-center gap-1.5">
          <Grid2x2 className="h-3.5 w-3.5 text-indigo-400" />
          <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-200">
            2D Net Map
          </span>
        </div>
        <button
          type="button"
          onClick={toggleNetMap}
          className="rounded-md p-0.5 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
          title="Hide 2D Net Map"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Classic 4x3 cross layout: U on row 1, L F R B on row 2, D on row 3 */}
      <div className="grid grid-cols-4 gap-1.5">
        <div />
        <MiniFace
          spec={FACE_SPECS.U}
          cubeState={cubeState}
          colorblindMode={colorblindMode}
          onSelectFace={selectCameraPreset}
        />
        <div />
        <div />

        <MiniFace
          spec={FACE_SPECS.L}
          cubeState={cubeState}
          colorblindMode={colorblindMode}
          onSelectFace={selectCameraPreset}
        />
        <MiniFace
          spec={FACE_SPECS.F}
          cubeState={cubeState}
          colorblindMode={colorblindMode}
          onSelectFace={selectCameraPreset}
        />
        <MiniFace
          spec={FACE_SPECS.R}
          cubeState={cubeState}
          colorblindMode={colorblindMode}
          onSelectFace={selectCameraPreset}
        />
        <MiniFace
          spec={FACE_SPECS.B}
          cubeState={cubeState}
          colorblindMode={colorblindMode}
          onSelectFace={selectCameraPreset}
        />

        <div />
        <MiniFace
          spec={FACE_SPECS.D}
          cubeState={cubeState}
          colorblindMode={colorblindMode}
          onSelectFace={selectCameraPreset}
        />
        <div />
        <div />
      </div>
    </section>
  );
};
