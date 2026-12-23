import { Compass, FlipVertical2, Rotate3d } from 'lucide-react';
import React from 'react';
import { getCenterColors } from '../core/cubeEngine';
import { getActivePalette } from '../core/skins';
import { CameraPresetId, StickerColor } from '../core/types';
import { useCubeStore } from '../store/useCubeStore';

interface PresetChip {
  id: CameraPresetId;
  label: string;
  keyHint: string;
  colorKey: StickerColor;
}

const FACE_PRESETS: PresetChip[] = [
  { id: 'front', label: 'Front', keyHint: '2', colorKey: 'G' },
  { id: 'back', label: 'Back', keyHint: '3', colorKey: 'B' },
  { id: 'top', label: 'Top', keyHint: '4', colorKey: 'W' },
  { id: 'bottom', label: 'Bottom', keyHint: '5', colorKey: 'Y' },
  { id: 'left', label: 'Left', keyHint: '6', colorKey: 'O' },
  { id: 'right', label: 'Right', keyHint: '7', colorKey: 'R' },
];

export const AngleSelector: React.FC = () => {
  const cameraPreset = useCubeStore((s) => s.cameraPreset);
  const cameraViewFaces = useCubeStore((s) => s.cameraViewFaces);
  const cubeState = useCubeStore((s) => s.cubeState);
  const colorblindMode = useCubeStore((s) => s.colorblindMode);
  const selectCameraPreset = useCubeStore((s) => s.selectCameraPreset);
  const flipCameraUpsideDown = useCubeStore((s) => s.flipCameraUpsideDown);

  const palette = getActivePalette(colorblindMode);
  const centers = getCenterColors(cubeState);
  const frontColor = palette[centers[cameraViewFaces.F]];
  const upColor = palette[centers[cameraViewFaces.U]];

  return (
    <section
      aria-label="Camera angle quick selector"
      className="fixed bottom-5 right-5 z-20 w-[244px] rounded-2xl border border-white/10 bg-zinc-950/75 p-3 backdrop-blur-xl shadow-2xl shadow-black/50"
    >
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <Compass className="h-3.5 w-3.5 text-indigo-400" />
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
            360° View
          </span>
        </div>
        <span className="inline-flex items-center gap-1 text-[10px] text-zinc-400">
          <Rotate3d className="h-3 w-3" />
          Right-drag / Arrows
        </span>
      </div>

      {/* Live orientation pill so view-relative keys stay intuitive even upside down */}
      <div className="mb-2 flex items-center justify-between rounded-lg bg-white/[0.04] px-2.5 py-1 text-[10px] text-zinc-400">
        <span className="inline-flex items-center gap-1">
          Front:
          <span
            className="inline-block h-2 w-2 rounded-full ring-1 ring-white/25"
            style={{ backgroundColor: frontColor.hex }}
          />
          <strong className="font-medium text-zinc-200">{frontColor.name}</strong>
        </span>
        <span className="inline-flex items-center gap-1">
          Top:
          <span
            className="inline-block h-2 w-2 rounded-full ring-1 ring-white/25"
            style={{ backgroundColor: upColor.hex }}
          />
          <strong className="font-medium text-zinc-200">{upColor.name}</strong>
        </span>
      </div>

      {/* Isometric + Flip 180° row */}
      <div className="mb-1.5 grid grid-cols-2 gap-1.5">
        <button
          onClick={() => selectCameraPreset('iso')}
          className={`flex items-center justify-between rounded-xl px-2.5 py-1.5 text-[11px] font-medium transition cursor-pointer ${
            cameraPreset === 'iso'
              ? 'bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-400/50'
              : 'bg-white/[0.05] text-zinc-300 hover:bg-white/10 hover:text-white'
          }`}
          title="Reset to default Isometric view (Key 0 or 1)"
        >
          <span>Isometric</span>
          <kbd className="font-mono text-[10px] text-zinc-500">1</kbd>
        </button>

        <button
          onClick={flipCameraUpsideDown}
          className="flex items-center justify-between rounded-xl bg-white/[0.05] px-2.5 py-1.5 text-[11px] font-medium text-zinc-300 transition hover:bg-white/10 hover:text-white cursor-pointer"
          title="Flip cube 180° upside down (Key V)"
        >
          <span className="inline-flex items-center gap-1">
            <FlipVertical2 className="h-3 w-3 text-indigo-300" />
            Flip 180°
          </span>
          <kbd className="font-mono text-[10px] text-zinc-500">V</kbd>
        </button>
      </div>

      {/* 6 cardinal faces grid */}
      <div className="grid grid-cols-3 gap-1.5">
        {FACE_PRESETS.map((preset) => {
          const active = cameraPreset === preset.id;
          return (
            <button
              key={preset.id}
              onClick={() => selectCameraPreset(preset.id)}
              className={`group flex flex-col items-start rounded-xl px-2.5 py-1.5 text-left transition cursor-pointer ${
                active
                  ? 'bg-indigo-500/25 text-white ring-1 ring-indigo-400/50'
                  : 'bg-white/[0.05] text-zinc-300 hover:bg-white/10 hover:text-white'
              }`}
              title={`Look at ${preset.label} face (Key ${preset.keyHint})`}
            >
              <div className="flex w-full items-center justify-between">
                <span
                  className="h-2 w-2 rounded-full ring-1 ring-white/25"
                  style={{ backgroundColor: palette[preset.colorKey].hex }}
                />
                <kbd className="font-mono text-[9px] text-zinc-500 group-hover:text-zinc-300">
                  {preset.keyHint}
                </kbd>
              </div>
              <span className="mt-1 text-[11px] font-medium">{preset.label}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
};
