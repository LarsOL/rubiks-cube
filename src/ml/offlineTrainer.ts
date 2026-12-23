import { createNeuralModel } from './models/neuralModel';
import { REWARD_PRESETS } from './reward';
import { runTrainingLoop } from './trainers/runTraining';
import {
  DEFAULT_NEURAL_CONFIG,
  DEFAULT_SEARCH_CONFIG,
  DEFAULT_TREE_CONFIG,
  isNeuralFamily,
  ModelArtifactMeta,
  PretrainedManifestEntry,
  TrainingConfig,
} from './types';

export interface OfflinePresetSpec {
  id: string;
  fileSlug: string;
  badge: string;
  description: string;
  config: TrainingConfig;
}

export const OFFLINE_PRESETS: OfflinePresetSpec[] = [
  {
    id: 'pretrained-efficientcube-resnet',
    fileSlug: 'efficientcube-resnet-lite',
    badge: 'NN · Beam',
    description:
      'Self-supervised EfficientCube ResNet-MLP (Float16) paired with Batched Beam Search.',
    config: {
      name: 'EfficientCube ResNet-Lite',
      paradigm: 'efficientcube',
      modelFamily: 'resnet-mlp',
      encoding: 'facelet-onehot',
      actionSpace: 12,
      maxScrambleDepth: 10,
      curriculumAutoAdvance: true,
      curriculumThreshold: 0.82,
      totalSteps: 2000,
      batchSize: 512,
      evalInterval: 60,
      backend: 'wasm',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['sparse-deepcubea'].config,
      neural: {
        ...DEFAULT_NEURAL_CONFIG,
        hiddenUnits: [256],
        residualBlocks: 3,
        learningRate: 0.0025,
      },
      tree: DEFAULT_TREE_CONFIG,
      search: {
        ...DEFAULT_SEARCH_CONFIG,
        strategy: 'beam',
        beamWidth: 256,
        maxDepth: 18,
        maxNodes: 12000,
        maxTimeMs: 3500,
      },
    },
  },
  {
    id: 'pretrained-adi-gbdt',
    fileSlug: 'adi-gbdt-heuristic',
    badge: 'GBDT · A*',
    description:
      'Gradient Boosted Decision Trees trained via DeepCubeA Autodidactic Value Iteration with Weighted A*.',
    config: {
      name: 'GBDT Cost-to-Go (ADI)',
      paradigm: 'adi',
      modelFamily: 'gbdt',
      encoding: 'cubie-engineered',
      actionSpace: 12,
      maxScrambleDepth: 6,
      curriculumAutoAdvance: true,
      curriculumThreshold: 0.78,
      totalSteps: 64,
      batchSize: 512,
      evalInterval: 16,
      backend: 'cpu',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['sparse-deepcubea'].config,
      neural: DEFAULT_NEURAL_CONFIG,
      tree: {
        ...DEFAULT_TREE_CONFIG,
        numTrees: 64,
        maxDepth: 6,
        learningRate: 0.12,
        maxFeaturesRatio: 0.55,
      },
      search: {
        ...DEFAULT_SEARCH_CONFIG,
        strategy: 'weighted-astar',
        astarWeight: 0.85,
        beamWidth: 64,
        maxDepth: 12,
        maxNodes: 3000,
        maxTimeMs: 2500,
      },
    },
  },
  {
    id: 'pretrained-rf-policy',
    fileSlug: 'rf-policy-forest',
    badge: 'RF · Beam',
    description:
      '40-tree TypedArray Random Forest policy trained on engineered cubie features + Beam Search.',
    config: {
      name: 'Random Forest Policy (40 trees)',
      paradigm: 'efficientcube',
      modelFamily: 'random-forest',
      encoding: 'cubie-engineered',
      actionSpace: 12,
      maxScrambleDepth: 6,
      curriculumAutoAdvance: true,
      curriculumThreshold: 0.78,
      totalSteps: 56,
      batchSize: 512,
      evalInterval: 20,
      backend: 'wasm',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['balanced-pbrs'].config,
      neural: DEFAULT_NEURAL_CONFIG,
      tree: {
        ...DEFAULT_TREE_CONFIG,
        numTrees: 56,
        maxDepth: 10,
        minSamplesSplit: 5,
        maxFeaturesRatio: 0.35,
      },
      search: {
        ...DEFAULT_SEARCH_CONFIG,
        strategy: 'beam',
        beamWidth: 64,
        maxDepth: 12,
        maxNodes: 3000,
        maxTimeMs: 2500,
      },
    },
  },
  {
    id: 'pretrained-dqn-mlp',
    fileSlug: 'dqn-pbrs-mlp',
    badge: 'DQN · RL',
    description:
      'Double DQN MLP trained with Potential-Based Reward Shaping (Balanced PBRS) + Beam Search.',
    config: {
      name: 'Double DQN (Balanced PBRS)',
      paradigm: 'dqn',
      modelFamily: 'mlp',
      encoding: 'facelet-onehot',
      actionSpace: 12,
      maxScrambleDepth: 8,
      curriculumAutoAdvance: true,
      curriculumThreshold: 0.75,
      totalSteps: 2000,
      batchSize: 256,
      evalInterval: 60,
      backend: 'wasm',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['balanced-pbrs'].config,
      neural: {
        ...DEFAULT_NEURAL_CONFIG,
        hiddenUnits: [192, 128],
        learningRate: 0.0015,
      },
      tree: DEFAULT_TREE_CONFIG,
      search: {
        ...DEFAULT_SEARCH_CONFIG,
        strategy: 'beam',
        beamWidth: 192,
        maxDepth: 14,
        maxNodes: 8000,
        maxTimeMs: 3000,
      },
    },
  },
];

export async function trainOfflinePreset(spec: OfflinePresetSpec): Promise<{
  meta: ModelArtifactMeta;
  blob: ArrayBuffer;
  manifestEntry: PretrainedManifestEntry;
}> {
  const outcome = await runTrainingLoop(spec.config, {
    createModel: isNeuralFamily(spec.config.modelFamily)
      ? async (cfg, mode) => createNeuralModel(cfg, mode)
      : undefined,
  });

  const blob = await outcome.model.serialize();
  outcome.model.dispose();

  const meta: ModelArtifactMeta = {
    ...outcome.meta,
    id: spec.id,
    name: spec.config.name,
    source: 'pretrained',
    description: spec.description,
    sizeBytes: blob.byteLength,
  };

  const manifestEntry: PretrainedManifestEntry = {
    id: spec.id,
    name: spec.config.name,
    description: spec.description,
    paradigm: spec.config.paradigm,
    modelFamily: spec.config.modelFamily,
    badge: spec.badge,
    metaUrl: `./models/${spec.fileSlug}.json`,
    weightsUrl: `./models/${spec.fileSlug}.bin`,
    sizeKB: Math.max(1, Math.round(blob.byteLength / 1024)),
  };

  return { meta, blob, manifestEntry };
}
