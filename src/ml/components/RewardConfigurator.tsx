import { AlertTriangle, Sparkles } from 'lucide-react';
import React, { useMemo } from 'react';
import { previewRewardSamples, REWARD_PRESETS } from '../reward';
import { RewardConfig, RewardPresetId } from '../types';

interface RewardConfiguratorProps {
  reward: RewardConfig;
  onSelectPreset: (id: Exclude<RewardPresetId, 'custom'>) => void;
  onChange: (patch: Partial<RewardConfig>) => void;
}

const SLIDERS: {
  key: keyof RewardConfig;
  label: string;
  min: number;
  max: number;
  step: number;
}[] = [
  { key: 'solvedBonus', label: 'Solved Bonus (+)', min: 1, max: 25, step: 0.5 },
  { key: 'stepPenalty', label: 'Step Penalty (−)', min: 0, max: 2, step: 0.05 },
  { key: 'cubieDeltaWeight', label: 'Cubie Potential Δ', min: 0, max: 5, step: 0.2 },
  { key: 'stageDeltaWeight', label: 'CFOP Stage Potential Δ', min: 0, max: 6, step: 0.2 },
  { key: 'backtrackPenalty', label: 'Backtrack Penalty (−)', min: 0, max: 1.5, step: 0.05 },
  { key: 'rawStickerReward', label: 'Raw Sticker Reward (Non-PBRS)', min: 0, max: 1.5, step: 0.1 },
  { key: 'gamma', label: 'Discount γ', min: 0.8, max: 0.99, step: 0.01 },
];

export const RewardConfigurator: React.FC<RewardConfiguratorProps> = ({
  reward,
  onSelectPreset,
  onChange,
}) => {
  const samples = useMemo(() => previewRewardSamples(reward), [reward]);

  return (
    <div className="space-y-3 rounded-xl border border-white/10 bg-white/[0.025] p-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <Sparkles className="h-3.5 w-3.5 text-amber-400" />
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
            Reward Function Designer
          </span>
        </div>
        <span className="rounded bg-white/8 px-1.5 py-0.5 font-mono text-[9px] text-zinc-300">
          {reward.presetId}
        </span>
      </div>

      {/* Presets */}
      <div className="grid grid-cols-2 gap-1.5">
        {Object.values(REWARD_PRESETS).map((preset) => {
          const active = reward.presetId === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => onSelectPreset(preset.id)}
              className={`rounded-lg border px-2.5 py-1.5 text-left transition cursor-pointer ${
                active
                  ? 'border-indigo-400/50 bg-indigo-500/20 text-white'
                  : 'border-white/8 bg-white/[0.03] text-zinc-300 hover:bg-white/[0.07]'
              }`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="truncate text-[11px] font-semibold">{preset.name}</span>
              </div>
              <span
                className={`text-[9px] font-medium ${
                  preset.warning ? 'text-amber-300' : 'text-indigo-300/80'
                }`}
              >
                {preset.badge}
              </span>
            </button>
          );
        })}
      </div>

      {reward.rawStickerReward > 0 && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-2 text-[10px] text-amber-200">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" />
          <span>
            Raw non-potential sticker reward is active — watch how it can cause oscillation / reward hacking compared to Potential-Based Shaping (PBRS)!
          </span>
        </div>
      )}

      {/* Sliders */}
      <div className="grid grid-cols-2 gap-x-3 gap-y-2">
        {SLIDERS.map((s) => {
          const val = reward[s.key] as number;
          return (
            <label key={s.key} className="space-y-0.5">
              <div className="flex items-center justify-between text-[10px]">
                <span className="text-zinc-400">{s.label}</span>
                <span className="font-mono text-zinc-200">{val}</span>
              </div>
              <input
                type="range"
                min={s.min}
                max={s.max}
                step={s.step}
                value={val}
                onChange={(e) => onChange({ [s.key]: parseFloat(e.target.value) })}
                className="w-full accent-indigo-400 cursor-pointer"
              />
            </label>
          );
        })}
      </div>

      {/* Live Canonical Transition Preview */}
      <div className="space-y-1 border-t border-white/10 pt-2">
        <span className="text-[10px] font-medium text-zinc-400">
          Live Reward Preview (Sample Transitions)
        </span>
        <div className="grid grid-cols-2 gap-1.5">
          {samples.map((s) => (
            <div
              key={s.label}
              className="flex items-center justify-between gap-2 rounded-lg bg-zinc-950/70 px-2 py-1 text-[10px]"
              title={s.description}
            >
              <span className="truncate text-zinc-400">{s.label}</span>
              <span
                className={`shrink-0 font-mono font-semibold ${
                  s.reward > 0 ? 'text-emerald-300' : 'text-rose-300'
                }`}
              >
                {s.reward > 0 ? `+${s.reward}` : s.reward}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
