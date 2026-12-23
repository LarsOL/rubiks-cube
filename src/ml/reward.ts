import {
  applyFaceletMoveByIndex,
  createSolvedFacelets,
  FaceletArray,
  getInverseActionIndex,
  isFaceletsSolved,
} from '../core/cubeEngine';
import { encodeFacelets } from './features';
import { RewardConfig, RewardPresetId } from './types';

export interface RewardPresetDefinition {
  id: Exclude<RewardPresetId, 'custom'>;
  name: string;
  badge: string;
  description: string;
  warning?: string;
  config: RewardConfig;
}

export const REWARD_PRESETS: Record<
  Exclude<RewardPresetId, 'custom'>,
  RewardPresetDefinition
> = {
  'balanced-pbrs': {
    id: 'balanced-pbrs',
    name: 'Balanced Potential-Shaped',
    badge: 'Recommended',
    description:
      'Mathematically sound Potential-Based Reward Shaping (γΦ(s′) − Φ(s)) with solved bonus, step penalty, and backtrack guard.',
    config: {
      presetId: 'balanced-pbrs',
      solvedBonus: 10.0,
      stepPenalty: 0.12,
      cubieDeltaWeight: 1.8,
      stageDeltaWeight: 2.2,
      stickerDeltaWeight: 0.4,
      rawStickerReward: 0,
      backtrackPenalty: 0.25,
      gamma: 0.96,
    },
  },
  'sparse-deepcubea': {
    id: 'sparse-deepcubea',
    name: 'Sparse Shortest-Path (DeepCubeA)',
    badge: 'Pure Optimal',
    description:
      'Pure shortest-path objective (+10 solved, −1.0 per step, zero shaping). Ideal for Autodidactic Value Iteration (ADI).',
    config: {
      presetId: 'sparse-deepcubea',
      solvedBonus: 10.0,
      stepPenalty: 1.0,
      cubieDeltaWeight: 0,
      stageDeltaWeight: 0,
      stickerDeltaWeight: 0,
      rawStickerReward: 0,
      backtrackPenalty: 0,
      gamma: 0.99,
    },
  },
  'cfop-stages': {
    id: 'cfop-stages',
    name: 'CFOP Stage Milestones',
    badge: 'Human-Aligned',
    description:
      'Emphasizes progressive Cross → Bottom Layer → Middle Layer → Top Cross → OLL milestones via potential deltas.',
    config: {
      presetId: 'cfop-stages',
      solvedBonus: 12.0,
      stepPenalty: 0.1,
      cubieDeltaWeight: 0.8,
      stageDeltaWeight: 4.0,
      stickerDeltaWeight: 0.2,
      rawStickerReward: 0,
      backtrackPenalty: 0.3,
      gamma: 0.96,
    },
  },
  'naive-stickers': {
    id: 'naive-stickers',
    name: 'Naive Sticker Count',
    badge: 'Anti-Pattern Demo',
    description:
      'Pays raw reward for matching stickers every step. Classic RL trap — try it to observe reward hacking & oscillation!',
    warning:
      'Non-potential dense rewards can cause agents to loop around high-sticker states instead of solving.',
    config: {
      presetId: 'naive-stickers',
      solvedBonus: 5.0,
      stepPenalty: 0.05,
      cubieDeltaWeight: 0,
      stageDeltaWeight: 0,
      stickerDeltaWeight: 0,
      rawStickerReward: 0.6,
      backtrackPenalty: 0,
      gamma: 0.95,
    },
  },
};

export interface StatePotentials {
  stickerRatio: number; // 0..1
  cubieRatio: number; // 0..1
  stageRatio: number; // 0..1
}

const tmpFeat = new Float32Array(60);

/** Fast potential metrics extracted from engineered cubie/stage features */
export function computeStatePotentials(facelets: FaceletArray): StatePotentials {
  encodeFacelets(facelets, 'cubie-engineered', tmpFeat);

  // Average of 20 cubies (indices 6..25)
  let cubieSum = 0;
  for (let i = 6; i < 26; i++) cubieSum += tmpFeat[i];
  const cubieRatio = cubieSum / 20;

  // Weighted CFOP stage progress (indices 42..46: cross, bottom, middle, top cross, OLL)
  const stageRatio =
    tmpFeat[42] * 0.2 +
    tmpFeat[43] * 0.25 +
    tmpFeat[44] * 0.25 +
    tmpFeat[45] * 0.15 +
    tmpFeat[46] * 0.15;

  const stickerRatio = tmpFeat[47];
  return { stickerRatio, cubieRatio, stageRatio };
}

function potentialValue(p: StatePotentials, cfg: RewardConfig): number {
  return (
    p.cubieRatio * cfg.cubieDeltaWeight +
    p.stageRatio * cfg.stageDeltaWeight +
    p.stickerRatio * cfg.stickerDeltaWeight
  );
}

/**
 * Evaluates R(s, a, s') using the user's composable reward configuration.
 * Uses Potential-Based Reward Shaping (γ·Φ(s') - Φ(s)) for delta terms.
 */
export function computeTransitionReward(
  prevState: FaceletArray,
  actionIdx: number,
  nextState: FaceletArray,
  prevActionIdx: number,
  actionSpace: 12 | 18,
  cfg: RewardConfig
): number {
  let reward = -cfg.stepPenalty;

  const solved = isFaceletsSolved(nextState);
  if (solved) {
    reward += cfg.solvedBonus;
  }

  const needsPotentials =
    cfg.cubieDeltaWeight !== 0 ||
    cfg.stageDeltaWeight !== 0 ||
    cfg.stickerDeltaWeight !== 0 ||
    cfg.rawStickerReward !== 0;

  if (needsPotentials) {
    const pPrev = computeStatePotentials(prevState);
    const pNext = computeStatePotentials(nextState);

    // Potential-based shaping F(s, a, s') = gamma * Phi(s') - Phi(s)
    const phiPrev = potentialValue(pPrev, cfg);
    const phiNext = solved ? potentialValue(pNext, cfg) : cfg.gamma * potentialValue(pNext, cfg);
    reward += phiNext - phiPrev;

    if (cfg.rawStickerReward !== 0) {
      reward += pNext.stickerRatio * cfg.rawStickerReward;
    }
  }

  // Optional immediate backtrack penalty (e.g. R followed immediately by R')
  if (
    cfg.backtrackPenalty > 0 &&
    prevActionIdx >= 0 &&
    getInverseActionIndex(prevActionIdx, actionSpace) === actionIdx
  ) {
    reward -= cfg.backtrackPenalty;
  }

  return reward;
}

export interface RewardPreviewSample {
  label: string;
  description: string;
  reward: number;
}

/** Evaluates 4 canonical transitions so users can inspect their reward function live */
export function previewRewardSamples(cfg: RewardConfig): RewardPreviewSample[] {
  const solved = createSolvedFacelets();
  const afterR = applyFaceletMoveByIndex(solved, 2, 12); // R
  const afterRU = applyFaceletMoveByIndex(afterR, 0, 12); // R U
  const afterRUF = applyFaceletMoveByIndex(afterRU, 4, 12); // R U F

  return [
    {
      label: 'Finish Solve (1 move → Solved)',
      description: "From 1 move away (R), applying R' to solve the cube",
      reward: Number(computeTransitionReward(afterR, 3, solved, -1, 12, cfg).toFixed(3)),
    },
    {
      label: 'Progress Step (3 → 2 moves away)',
      description: "From R U F, applying F' to move closer to solved",
      reward: Number(computeTransitionReward(afterRUF, 5, afterRU, -1, 12, cfg).toFixed(3)),
    },
    {
      label: 'Wrong Turn (1 → 2 moves away)',
      description: 'From R, applying U (moving further from solved)',
      reward: Number(computeTransitionReward(afterR, 0, afterRU, 2, 12, cfg).toFixed(3)),
    },
    {
      label: 'Oscillation / Backtrack (U → U′)',
      description: "Immediately reversing the previous turn (U followed by U')",
      reward: Number(computeTransitionReward(afterRU, 1, afterR, 0, 12, cfg).toFixed(3)),
    },
  ];
}
