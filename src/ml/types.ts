import { MoveNotation } from '../core/types';

export type TrainingParadigm = 'efficientcube' | 'adi' | 'dqn' | 'imitation';

export type ModelFamily =
  | 'resnet-mlp'
  | 'mlp'
  | 'cubie-attention'
  | 'random-forest'
  | 'extra-trees'
  | 'gbdt'
  | 'linear';

export type FeatureEncoding = 'facelet-onehot' | 'cubie-engineered' | 'hybrid';

export type SearchStrategy = 'greedy' | 'beam' | 'weighted-astar';

export type RewardPresetId =
  | 'balanced-pbrs'
  | 'sparse-deepcubea'
  | 'cfop-stages'
  | 'naive-stickers'
  | 'custom';

export type ComputeBackend = 'auto' | 'webgpu' | 'webgl' | 'wasm' | 'cpu';

export type ThermalMode = 'eco' | 'balanced' | 'turbo';

export interface RewardConfig {
  presetId: RewardPresetId;
  solvedBonus: number;
  stepPenalty: number;
  /** Potential-based delta weight for solved cubies */
  cubieDeltaWeight: number;
  /** Potential-based delta weight for CFOP stages (Cross/F2L/OLL/PLL) */
  stageDeltaWeight: number;
  /** Potential-based delta weight for matching stickers */
  stickerDeltaWeight: number;
  /** Non-potential raw sticker reward (for demonstrating reward hacking!) */
  rawStickerReward: number;
  /** Penalty for immediately undoing the previous move (e.g. R -> R') */
  backtrackPenalty: number;
  /** Discount factor gamma for Bellman / PBRS */
  gamma: number;
}

export interface NeuralArchConfig {
  hiddenUnits: number[];
  residualBlocks: number;
  activation: 'relu' | 'gelu' | 'elu';
  useLayerNorm: boolean;
  dropout: number;
  attentionDim: number;
  attentionHeads: number;
  learningRate: number;
}

export interface TreeArchConfig {
  numTrees: number;
  maxDepth: number;
  minSamplesSplit: number;
  maxFeaturesRatio: number;
  learningRate: number; // used by GBDT & Linear
  l2Reg: number; // used by Linear / Ridge
}

export interface SearchConfig {
  strategy: SearchStrategy;
  beamWidth: number;
  astarWeight: number;
  maxDepth: number;
  maxNodes: number;
  maxTimeMs: number;
}

export interface TrainingConfig {
  name: string;
  paradigm: TrainingParadigm;
  modelFamily: ModelFamily;
  encoding: FeatureEncoding;
  actionSpace: 12 | 18;
  maxScrambleDepth: number;
  curriculumAutoAdvance: boolean;
  curriculumThreshold: number; // 0..1 solve rate to advance depth
  totalSteps: number;
  batchSize: number;
  evalInterval: number;
  backend: ComputeBackend;
  thermalMode: ThermalMode;
  imitationTeacher: 'kociemba' | 'cfop';
  reward: RewardConfig;
  neural: NeuralArchConfig;
  tree: TreeArchConfig;
  search: SearchConfig;
}

export interface TrainingMetricPoint {
  step: number;
  loss: number;
  valLoss?: number;
  avgReward?: number;
  avgSolveLength?: number;
  curriculumDepth: number;
  stepsPerSec: number;
  timestamp: number;
}

export interface DepthEvalResult {
  depth: number;
  solvedCount: number;
  totalCount: number;
  solveRate: number; // 0..1
  avgMoves: number;
}

export interface CalibrationPoint {
  trueDepth: number;
  predictedDistance: number;
}

export interface FeatureImportanceItem {
  featureIndex: number;
  name: string;
  importance: number; // normalized 0..1
}

export interface BackendBenchmarkResult {
  backend: 'webgpu' | 'webgl' | 'wasm' | 'cpu';
  label: string;
  msPerStep: number;
  stepsPerSec: number;
  error?: string;
}

export interface TrainingProgressSnapshot {
  status: 'idle' | 'initializing' | 'training' | 'paused' | 'stopped' | 'completed' | 'error';
  activeBackend: string;
  backendBenchmarks?: BackendBenchmarkResult[];
  currentStep: number;
  totalSteps: number;
  curriculumDepth: number;
  elapsedMs: number;
  stepsPerSec: number;
  currentLr?: number;
  paramCount: number;
  history: TrainingMetricPoint[];
  evalByDepth: DepthEvalResult[];
  calibration: CalibrationPoint[];
  featureImportances: FeatureImportanceItem[];
  error?: string;
}

export interface ModelArtifactMeta {
  version: 1;
  id: string;
  name: string;
  source: 'pretrained' | 'user';
  description: string;
  paradigm: TrainingParadigm;
  modelFamily: ModelFamily;
  encoding: FeatureEncoding;
  actionSpace: 12 | 18;
  quantization: 'float32' | 'float16' | 'typed-tree';
  paramCount: number;
  sizeBytes: number;
  maxDepthTrained: number;
  rewardConfig: RewardConfig;
  neuralConfig?: NeuralArchConfig;
  treeConfig?: TreeArchConfig;
  defaultSearch: SearchConfig;
  evalByDepth: DepthEvalResult[];
  lossHistory: TrainingMetricPoint[];
  featureImportances?: FeatureImportanceItem[];
  createdAt: number;
}

export interface PretrainedManifestEntry {
  id: string;
  name: string;
  description: string;
  paradigm: TrainingParadigm;
  modelFamily: ModelFamily;
  badge: string;
  metaUrl: string;
  weightsUrl: string;
  sizeKB: number;
}

export interface PretrainedManifest {
  version: 1;
  models: PretrainedManifestEntry[];
}

export interface SearchResult {
  solved: boolean;
  moves: MoveNotation[];
  nodesExpanded: number;
  elapsedMs: number;
  bestHeuristic: number;
}

export const DEFAULT_NEURAL_CONFIG: NeuralArchConfig = {
  hiddenUnits: [256, 256],
  residualBlocks: 3,
  activation: 'relu',
  useLayerNorm: false,
  dropout: 0,
  attentionDim: 32,
  attentionHeads: 2,
  learningRate: 0.0025,
};

export const DEFAULT_TREE_CONFIG: TreeArchConfig = {
  numTrees: 48,
  maxDepth: 10,
  minSamplesSplit: 6,
  maxFeaturesRatio: 0.35,
  learningRate: 0.12,
  l2Reg: 0.01,
};

export const DEFAULT_SEARCH_CONFIG: SearchConfig = {
  strategy: 'beam',
  beamWidth: 128,
  astarWeight: 0.8,
  maxDepth: 22,
  maxNodes: 8000,
  maxTimeMs: 3000,
};

export function isNeuralFamily(family: ModelFamily): boolean {
  return family === 'resnet-mlp' || family === 'mlp' || family === 'cubie-attention';
}

export interface RecommendedTrainingConstants {
  batchSize: number;
  totalSteps: number;
  evalInterval: number;
  learningRate: number;
  maxScrambleDepth: number;
}

/**
 * Selects long-run (1k-5k+ step) throughput- and convergence-optimized defaults per (paradigm, modelFamily):
 * - EfficientCube NNs: 4,000 steps x 512 batch (~2M samples) with calm 0.0025 Adam LR targeting depth 10
 * - ADI NNs: 3,000 steps x 256 batch (3,072 neighbor evals/step) with 0.002 LR targeting depth 10
 * - DQN NNs: 5,000 steps x 256 batch with 0.0015 LR for stable long TD bootstrapping targeting depth 8
 * - Tree ensembles: 512 samples/split, 1 step per tree, targeting depth 6
 */
export function getRecommendedTrainingConstants(
  paradigm: TrainingParadigm,
  modelFamily: ModelFamily,
  numTrees = DEFAULT_TREE_CONFIG.numTrees
): RecommendedTrainingConstants {
  if (isNeuralFamily(modelFamily)) {
    if (paradigm === 'efficientcube') {
      return {
        batchSize: 512,
        totalSteps: 4000,
        evalInterval: 60,
        learningRate: 0.0025,
        maxScrambleDepth: 10,
      };
    }
    if (paradigm === 'adi') {
      return {
        batchSize: 256,
        totalSteps: 3000,
        evalInterval: 60,
        learningRate: 0.002,
        maxScrambleDepth: 10,
      };
    }
    if (paradigm === 'dqn') {
      return {
        batchSize: 256,
        totalSteps: 5000,
        evalInterval: 60,
        learningRate: 0.0015,
        maxScrambleDepth: 8,
      };
    }
    return {
      batchSize: 256,
      totalSteps: 1000,
      evalInterval: 60,
      learningRate: 0.0025,
      maxScrambleDepth: 10,
    };
  }

  if (modelFamily === 'random-forest' || modelFamily === 'extra-trees' || modelFamily === 'gbdt') {
    const totalSteps = Math.max(16, numTrees);
    return {
      batchSize: 512,
      totalSteps,
      evalInterval: Math.max(10, Math.floor(totalSteps / 4)),
      learningRate: DEFAULT_TREE_CONFIG.learningRate,
      maxScrambleDepth: 6,
    };
  }

  return {
    batchSize: 512,
    totalSteps: 1000,
    evalInterval: 100,
    learningRate: DEFAULT_TREE_CONFIG.learningRate,
    maxScrambleDepth: 6,
  };
}

export type TrainingSizePreset = 'small' | 'medium' | 'large';

export interface TrainingSizePresetValues {
  size: TrainingSizePreset;
  label: string;
  depthRange: string;
  maxScrambleDepth: number;
  totalSteps: number;
  batchSize: number;
  evalInterval: number;
  learningRate: number;
  hiddenUnits: number[];
  residualBlocks: number;
  beamWidth: number;
  maxDepth: number;
  maxNodes: number;
  maxTimeMs: number;
}

/**
 * Returns full end-to-end training & search hyperparameters for Small (d=5-7),
 * Medium (d=7-10), or Large (d=10-20 / 200k steps) runs.
 */
export function getTrainingSizePreset(
  size: TrainingSizePreset,
  paradigm: TrainingParadigm,
  modelFamily: ModelFamily,
  numTrees = DEFAULT_TREE_CONFIG.numTrees
): TrainingSizePresetValues {
  const isNN = isNeuralFamily(modelFamily);
  const isTree =
    modelFamily === 'random-forest' || modelFamily === 'extra-trees' || modelFamily === 'gbdt';

  if (size === 'small') {
    const totalSteps = isTree ? Math.max(24, Math.min(48, numTrees)) : 1000;
    return {
      size,
      label: 'Small (Depth 5–7)',
      depthRange: '5–7',
      maxScrambleDepth: 6,
      totalSteps,
      batchSize: isNN && paradigm !== 'efficientcube' ? 256 : 512,
      evalInterval: isTree ? Math.max(10, Math.floor(totalSteps / 4)) : 60,
      learningRate: isNN ? (paradigm === 'dqn' ? 0.002 : 0.003) : DEFAULT_TREE_CONFIG.learningRate,
      hiddenUnits: [128, 128],
      residualBlocks: 2,
      beamWidth: 96,
      maxDepth: 14,
      maxNodes: 4000,
      maxTimeMs: 2500,
    };
  }

  if (size === 'medium') {
    const totalSteps = isTree
      ? Math.max(48, numTrees)
      : paradigm === 'dqn'
        ? 8000
        : paradigm === 'adi'
          ? 4000
          : paradigm === 'imitation'
            ? 2000
            : 5000;
    return {
      size,
      label: 'Medium (Depth 7–10)',
      depthRange: '7–10',
      maxScrambleDepth: isTree ? 7 : 10,
      totalSteps,
      batchSize: isNN && paradigm !== 'efficientcube' ? 256 : 512,
      evalInterval: isTree ? Math.max(12, Math.floor(totalSteps / 4)) : 100,
      learningRate: isNN
        ? paradigm === 'dqn'
          ? 0.0015
          : paradigm === 'adi'
            ? 0.002
            : 0.0025
        : DEFAULT_TREE_CONFIG.learningRate,
      hiddenUnits: [256, 256],
      residualBlocks: 3,
      beamWidth: 256,
      maxDepth: 20,
      maxNodes: 12000,
      maxTimeMs: 3500,
    };
  }

  // 'large': Depth 10-20 / 200k-step full-cube scale
  const totalSteps = isTree ? Math.max(80, numTrees) : 200000;
  return {
    size,
    label: 'Large (Depth 10–20 · 200k)',
    depthRange: '10–20',
    maxScrambleDepth: isTree ? 8 : 20,
    totalSteps,
    batchSize: isNN && paradigm === 'efficientcube' ? 1024 : isNN ? 256 : 512,
    evalInterval: isTree ? Math.max(16, Math.floor(totalSteps / 4)) : 1000,
    learningRate: isNN
      ? paradigm === 'dqn'
        ? 0.0008
        : 0.001
      : DEFAULT_TREE_CONFIG.learningRate,
    hiddenUnits: [512, 512],
    residualBlocks: 4,
    beamWidth: 512,
    maxDepth: 28,
    maxNodes: 25000,
    maxTimeMs: 6000,
  };
}
