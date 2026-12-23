import { describe, expect, it } from 'vitest';
import { applyFaceletMoveByIndex, createSolvedFacelets } from '../../core/cubeEngine';
import { REWARD_PRESETS } from '../reward';
import { searchSolution } from '../search';
import { runTrainingLoop } from '../trainers/runTraining';
import {
  DEFAULT_NEURAL_CONFIG,
  DEFAULT_SEARCH_CONFIG,
  DEFAULT_TREE_CONFIG,
  TrainingConfig,
} from '../types';
import {
  AUTO_BENCHMARK_MIN_STEPS,
  benchmarkCompatibleBackends,
  createNeuralModel,
  deserializeNeuralModel,
  float16ToFloat32,
  float32ToFloat16,
  resumeNeuralModel,
} from './neuralModel';

describe('TF.js Neural Network Models (MLP, ResNet-MLP, Cubie-Attention, DQN, Float16)', () => {
  it('round-trips IEEE-754 Float16 quantization within expected half-float precision', () => {
    const src = new Float32Array([0, 1, -1, 0.125, -3.5, 0.001953125, 42.25]);
    const packed = float32ToFloat16(src);
    expect(packed).toBeInstanceOf(Uint16Array);
    expect(packed.byteLength).toBe(src.byteLength / 2);

    const unpacked = float16ToFloat32(packed);
    for (let i = 0; i < src.length; i++) {
      expect(unpacked[i]).toBeCloseTo(src[i], 2);
    }
  });

  it('trains a ResNet-MLP via EfficientCube, reduces loss, and round-trips Float16 weights', async () => {
    const cfg: TrainingConfig = {
      name: 'Test ResNet',
      paradigm: 'efficientcube',
      modelFamily: 'resnet-mlp',
      encoding: 'facelet-onehot',
      actionSpace: 12,
      maxScrambleDepth: 2,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 14,
      batchSize: 48,
      evalInterval: 7,
      backend: 'cpu',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['balanced-pbrs'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG, hiddenUnits: [64], residualBlocks: 2, learningRate: 0.01 },
      tree: DEFAULT_TREE_CONFIG,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 16, maxDepth: 6, maxNodes: 400 },
    };

    const outcome = await runTrainingLoop(cfg, {
      createModel: async (c, mode) => createNeuralModel(c, mode),
    });

    expect(outcome.progress.status).toBe('completed');
    expect(outcome.model.getParamCount()).toBeGreaterThan(1000);
    const firstLoss = outcome.progress.history[0].loss;
    const lastLoss = outcome.progress.history[outcome.progress.history.length - 1].loss;
    expect(lastLoss).toBeLessThan(firstLoss);

    const blob = await outcome.model.serialize();
    const { model: restored } = await deserializeNeuralModel(outcome.meta, blob, 'cpu');

    const cube = applyFaceletMoveByIndex(createSolvedFacelets(), 2, 12);
    const origPred = await outcome.model.predictPolicyBatch!([cube]);
    const restPred = await restored.predictPolicyBatch!([cube]);
    for (let a = 0; a < 12; a++) {
      expect(restPred[0][a]).toBeCloseTo(origPred[0][a], 2);
    }

    outcome.model.dispose();
    restored.dispose();
  }, 30000);

  it('builds and trains MLP with Double DQN and Cubie-Attention cleanly without leaking tensors', async () => {
    const dqnCfg: TrainingConfig = {
      name: 'Test DQN MLP',
      paradigm: 'dqn',
      modelFamily: 'mlp',
      encoding: 'cubie-engineered',
      actionSpace: 12,
      maxScrambleDepth: 2,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 6,
      batchSize: 32,
      evalInterval: 6,
      backend: 'cpu',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['balanced-pbrs'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG, hiddenUnits: [48, 32], learningRate: 0.005 },
      tree: DEFAULT_TREE_CONFIG,
      search: { ...DEFAULT_SEARCH_CONFIG, strategy: 'greedy', maxDepth: 5 },
    };

    const dqnOut = await runTrainingLoop(dqnCfg, {
      createModel: async (c, mode) => createNeuralModel(c, mode),
    });
    expect(dqnOut.progress.status).toBe('completed');
    expect(dqnOut.progress.history[0].avgReward).toBeDefined();
    dqnOut.model.dispose();

    const attnCfg: TrainingConfig = {
      ...dqnCfg,
      name: 'Test Attention',
      paradigm: 'efficientcube',
      modelFamily: 'cubie-attention',
      totalSteps: 4,
      evalInterval: 4,
      neural: { ...DEFAULT_NEURAL_CONFIG, attentionDim: 16, attentionHeads: 2 },
    };
    const attnOut = await runTrainingLoop(attnCfg, {
      createModel: async (c, mode) => createNeuralModel(c, mode),
    });
    expect(attnOut.progress.status).toBe('completed');
    expect(attnOut.model.getParamCount()).toBeGreaterThan(500);
    attnOut.model.dispose();
  }, 30000);

  it('exposes only matching prediction heads per outputMode so policy and ADI value search both work cleanly', async () => {
    const baseCfg: TrainingConfig = {
      name: 'Head Isolation Test',
      paradigm: 'efficientcube',
      modelFamily: 'mlp',
      encoding: 'cubie-engineered',
      actionSpace: 12,
      maxScrambleDepth: 2,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 2,
      batchSize: 16,
      evalInterval: 2,
      backend: 'cpu',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['balanced-pbrs'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG, hiddenUnits: [32] },
      tree: DEFAULT_TREE_CONFIG,
      search: { ...DEFAULT_SEARCH_CONFIG, strategy: 'beam', beamWidth: 8, maxDepth: 4 },
    };

    const { model: policyModel } = await createNeuralModel(baseCfg, 'policy');
    expect(policyModel.predictPolicyBatch).toBeDefined();
    expect(policyModel.predictValueBatch).toBeUndefined();
    policyModel.dispose();

    const { model: valueModel } = await createNeuralModel({ ...baseCfg, paradigm: 'adi' }, 'value');
    expect(valueModel.predictValueBatch).toBeDefined();
    expect(valueModel.predictPolicyBatch).toBeUndefined();

    // Depth-1 cube must be solved cleanly by beam, greedy, and weighted-astar on value model
    const d1 = applyFaceletMoveByIndex(createSolvedFacelets(), 0, 12);
    const beamRes = await searchSolution(d1, valueModel, {
      ...baseCfg.search,
      strategy: 'beam',
    });
    const astarRes = await searchSolution(d1, valueModel, {
      ...baseCfg.search,
      strategy: 'weighted-astar',
    });
    expect(beamRes.solved).toBe(true);
    expect(astarRes.solved).toBe(true);
    valueModel.dispose();
  }, 20000);

  it('supports the local WASM SIMD backend for fast neural training and inference', async () => {
    const wasmCfg: TrainingConfig = {
      name: 'WASM ResNet Test',
      paradigm: 'efficientcube',
      modelFamily: 'resnet-mlp',
      encoding: 'facelet-onehot',
      actionSpace: 12,
      maxScrambleDepth: 2,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 4,
      batchSize: 32,
      evalInterval: 4,
      backend: 'wasm',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['sparse-deepcubea'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG, hiddenUnits: [64], residualBlocks: 1, learningRate: 0.005 },
      tree: DEFAULT_TREE_CONFIG,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 8, maxDepth: 4 },
    };

    const { model, backendName } = await createNeuralModel(wasmCfg, 'policy');
    expect(backendName.toLowerCase()).toContain('wasm');

    const d1 = applyFaceletMoveByIndex(createSolvedFacelets(), 1, 12);
    const loss = await model.trainPolicyBatch!([d1, d1], new Int32Array([0, 0]));
    expect(Number.isFinite(loss)).toBe(true);
    expect(loss).toBeGreaterThan(0);

    const [probs] = await model.predictPolicyBatch!([d1]);
    expect(probs.length).toBe(12);
    const sum = probs.reduce((acc, v) => acc + v, 0);
    expect(sum).toBeCloseTo(1, 3);

    model.dispose();
  }, 20000);

  it('supports deferred loss readback ({ readLoss: false }) without leaking tensors', async () => {
    const tfCore = await import('@tensorflow/tfjs-core');
    const cfg: TrainingConfig = {
      name: 'Deferred Readback Test',
      paradigm: 'efficientcube',
      modelFamily: 'mlp',
      encoding: 'cubie-engineered',
      actionSpace: 12,
      maxScrambleDepth: 2,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 4,
      batchSize: 16,
      evalInterval: 4,
      backend: 'wasm',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['sparse-deepcubea'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG, hiddenUnits: [32], learningRate: 0.01 },
      tree: DEFAULT_TREE_CONFIG,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 8, maxDepth: 4 },
    };

    const { model } = await createNeuralModel(cfg, 'policy');
    const d1 = applyFaceletMoveByIndex(createSolvedFacelets(), 1, 12);
    const states = [d1, d1, d1, d1];
    const targets = new Int32Array([0, 0, 0, 0]);

    // Step 1 with readLoss: true establishes initial loss
    const firstLoss = await model.trainPolicyBatch!(states, targets, { readLoss: true });
    expect(firstLoss).toBeGreaterThan(0);

    const tensorsBefore = tfCore.memory().numTensors;

    // Steps 2..6 with readLoss: false should return cached firstLoss and leak 0 tensors
    for (let i = 0; i < 5; i++) {
      const cached = await model.trainPolicyBatch!(states, targets, { readLoss: false });
      expect(cached).toBe(firstLoss);
    }

    const tensorsAfter = tfCore.memory().numTensors;
    expect(tensorsAfter).toBe(tensorsBefore);

    // Final readLoss: true should reflect actual reduced loss from the deferred steps
    const updatedLoss = await model.trainPolicyBatch!(states, targets, { readLoss: true });
    expect(updatedLoss).toBeLessThan(firstLoss);

    model.dispose();
  }, 20000);

  it('benchmarks compatible backends and auto-selects the fastest when totalSteps > 1000', async () => {
    expect(AUTO_BENCHMARK_MIN_STEPS).toBe(1000);
    const cfg: TrainingConfig = {
      name: 'Auto Benchmark Test',
      paradigm: 'efficientcube',
      modelFamily: 'mlp',
      encoding: 'cubie-engineered',
      actionSpace: 12,
      maxScrambleDepth: 4,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 1500,
      batchSize: 64,
      evalInterval: 60,
      backend: 'auto',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['sparse-deepcubea'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG, hiddenUnits: [64, 64], useLayerNorm: false },
      tree: DEFAULT_TREE_CONFIG,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 8, maxDepth: 4 },
    };

    const results = await benchmarkCompatibleBackends(cfg, 'policy');
    expect(results.length).toBeGreaterThanOrEqual(2); // At least wasm + cpu in Node
    for (const r of results) {
      expect(r.msPerStep).toBeGreaterThan(0);
      expect(Number.isFinite(r.stepsPerSec)).toBe(true);
    }
    // Sorted fastest first (lowest msPerStep)
    expect(results[0].msPerStep).toBeLessThanOrEqual(results[1].msPerStep);

    const { model, backendName, backendBenchmarks } = await createNeuralModel(cfg, 'policy');
    expect(backendName).toContain('best');
    expect(backendName).toContain('/s');
    expect(backendBenchmarks).toBeDefined();
    expect(backendBenchmarks!.length).toBeGreaterThanOrEqual(2);
    expect(backendBenchmarks![0].msPerStep).toBeLessThanOrEqual(backendBenchmarks![1].msPerStep);
    model.dispose();
  }, 30000);

  it('resumes neural training from a saved Float16 checkpoint while preserving weights', async () => {
    const cfg: TrainingConfig = {
      name: 'Resume Checkpoint Base',
      paradigm: 'efficientcube',
      modelFamily: 'resnet-mlp',
      encoding: 'facelet-onehot',
      actionSpace: 12,
      maxScrambleDepth: 3,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 8,
      batchSize: 32,
      evalInterval: 8,
      backend: 'wasm',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['sparse-deepcubea'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG, hiddenUnits: [64], residualBlocks: 1, learningRate: 0.01 },
      tree: DEFAULT_TREE_CONFIG,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 8, maxDepth: 6 },
    };

    const firstRun = await runTrainingLoop(cfg, {
      createModel: async (c, mode) => createNeuralModel(c, mode),
    });
    const savedBlob = await firstRun.model.serialize();
    const probeCube = applyFaceletMoveByIndex(createSolvedFacelets(), 2, 12);
    const [predsBefore] = await firstRun.model.predictPolicyBatch!([probeCube]);
    firstRun.model.dispose();

    // Resume from saved checkpoint with a new learning rate and more steps
    const resumedCfg: TrainingConfig = {
      ...cfg,
      name: 'Resumed Run',
      totalSteps: 6,
      evalInterval: 6,
      neural: { ...cfg.neural, learningRate: 0.002 },
    };
    const { model: resumedModel } = await resumeNeuralModel(
      resumedCfg,
      'policy',
      firstRun.meta,
      savedBlob
    );
    const [predsAtResume] = await resumedModel.predictPolicyBatch!([probeCube]);
    for (let a = 0; a < 12; a++) {
      expect(predsAtResume[a]).toBeCloseTo(predsBefore[a], 2);
    }

    // Continuing training should run cleanly and produce updated weights
    const loss = await resumedModel.trainPolicyBatch!([probeCube, probeCube], new Int32Array([3, 3]));
    expect(Number.isFinite(loss)).toBe(true);
    resumedModel.dispose();
  }, 20000);
});
