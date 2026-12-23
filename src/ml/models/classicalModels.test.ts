import { describe, expect, it } from 'vitest';
import { applyFaceletMoveByIndex, createSolvedFacelets } from '../../core/cubeEngine';
import { REWARD_PRESETS } from '../reward';
import { searchSolution } from '../search';
import { runTrainingLoop } from '../trainers/runTraining';
import { DEFAULT_NEURAL_CONFIG, DEFAULT_SEARCH_CONFIG, DEFAULT_TREE_CONFIG, TrainingConfig } from '../types';
import { deserializeClassicalModel } from './classicalModels';

function makeBaseConfig(overrides: Partial<TrainingConfig>): TrainingConfig {
  return {
    name: 'Test Run',
    paradigm: 'efficientcube',
    modelFamily: 'linear',
    encoding: 'cubie-engineered',
    actionSpace: 12,
    maxScrambleDepth: 3,
    curriculumAutoAdvance: true,
    curriculumThreshold: 0.75,
    totalSteps: 20,
    batchSize: 64,
    evalInterval: 10,
    backend: 'cpu',
    thermalMode: 'turbo',
    imitationTeacher: 'cfop',
    reward: REWARD_PRESETS['balanced-pbrs'].config,
    neural: DEFAULT_NEURAL_CONFIG,
    tree: { ...DEFAULT_TREE_CONFIG, numTrees: 12, maxDepth: 8 },
    search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 24, maxDepth: 8, maxNodes: 800 },
    ...overrides,
  };
}

describe('Classical TypedArray ML Models & Trainers', () => {
  it('trains a Linear Softmax model via EfficientCube to solve depth 1-2 scrambles and round-trips binary weights', async () => {
    const cfg = makeBaseConfig({
      modelFamily: 'linear',
      encoding: 'facelet-onehot',
      paradigm: 'efficientcube',
      maxScrambleDepth: 2,
      totalSteps: 40,
      batchSize: 64,
    });

    const outcome = await runTrainingLoop(cfg, {});
    expect(outcome.progress.status).toBe('completed');
    expect(outcome.progress.history.length).toBeGreaterThan(0);

    // Depth-1 eval solve rate should be very high!
    const d1 = outcome.progress.evalByDepth.find((e) => e.depth === 1);
    expect(d1?.solveRate).toBeGreaterThanOrEqual(0.8);

    // Binary serialization round-trip preserves exact predictions
    const blob = await outcome.model.serialize();
    expect(blob.byteLength).toBeGreaterThan(64);
    const restored = deserializeClassicalModel(outcome.meta, blob);

    const testCube = applyFaceletMoveByIndex(createSolvedFacelets(), 2, 12); // R
    const origPred = await outcome.model.predictPolicyBatch!([testCube]);
    const restPred = await restored.predictPolicyBatch!([testCube]);
    expect(Array.from(restPred[0])).toEqual(Array.from(origPred[0]));

    const res = await searchSolution(testCube, restored, cfg.search);
    expect(res.solved).toBe(true);
    expect(res.moves).toHaveLength(1);
  });

  it('trains a TypedArray Random Forest via EfficientCube with feature importances and binary round-trip', async () => {
    const cfg = makeBaseConfig({
      modelFamily: 'random-forest',
      encoding: 'cubie-engineered',
      paradigm: 'efficientcube',
      maxScrambleDepth: 2,
      totalSteps: 12,
      batchSize: 120,
      tree: { ...DEFAULT_TREE_CONFIG, numTrees: 12, maxDepth: 8 },
    });

    const outcome = await runTrainingLoop(cfg, {});
    expect(outcome.progress.status).toBe('completed');
    expect(outcome.progress.featureImportances.length).toBeGreaterThan(0);

    const d1 = outcome.progress.evalByDepth.find((e) => e.depth === 1);
    expect(d1?.solveRate).toBeGreaterThanOrEqual(0.75);

    const blob = await outcome.model.serialize();
    const restored = deserializeClassicalModel(outcome.meta, blob);

    const testCube = applyFaceletMoveByIndex(createSolvedFacelets(), 4, 12); // F
    const res = await searchSolution(testCube, restored, cfg.search);
    expect(res.solved).toBe(true);
  });

  it('trains ExtraTrees and GBDT value heuristics via DeepCubeA ADI and solves with Weighted A*', async () => {
    const gbdtCfg = makeBaseConfig({
      modelFamily: 'gbdt',
      encoding: 'cubie-engineered',
      paradigm: 'adi',
      maxScrambleDepth: 2,
      totalSteps: 14,
      batchSize: 96,
      tree: { ...DEFAULT_TREE_CONFIG, numTrees: 14, maxDepth: 4, learningRate: 0.18 },
      search: { ...DEFAULT_SEARCH_CONFIG, strategy: 'weighted-astar', maxDepth: 6, maxNodes: 600 },
    });

    const outcome = await runTrainingLoop(gbdtCfg, {});
    expect(outcome.progress.status).toBe('completed');
    expect(outcome.progress.calibration.length).toBeGreaterThan(0);

    const blob = await outcome.model.serialize();
    const restored = deserializeClassicalModel(outcome.meta, blob);

    const solved = createSolvedFacelets();
    const d2 = applyFaceletMoveByIndex(applyFaceletMoveByIndex(solved, 2, 12), 0, 12);
    const res = await searchSolution(d2, restored, gbdtCfg.search);
    expect(res.solved).toBe(true);
  });
});
