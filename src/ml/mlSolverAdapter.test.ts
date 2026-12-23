import { describe, expect, it } from 'vitest';
import { applyMoves, createSolvedCube, isCubeSolved } from '../core/cubeEngine';
import { MoveNotation } from '../core/types';
import { solverRegistry } from '../solvers/registry';
import { registerUserMlModel, unregisterUserMlModel } from './mlSolverAdapter';
import { REWARD_PRESETS } from './reward';
import { runTrainingLoop } from './trainers/runTraining';
import {
  DEFAULT_NEURAL_CONFIG,
  DEFAULT_SEARCH_CONFIG,
  DEFAULT_TREE_CONFIG,
  TrainingConfig,
} from './types';

describe('ML SolverPlugin Adapter & Reactive Registry Integration', () => {
  it('registers trained classical ML models into solverRegistry, notifies subscribers, and solves via SolverPlugin', async () => {
    const config: TrainingConfig = {
      name: 'Test Adapter RF',
      paradigm: 'efficientcube',
      modelFamily: 'random-forest',
      encoding: 'cubie-engineered',
      actionSpace: 12,
      maxScrambleDepth: 3,
      curriculumAutoAdvance: false,
      curriculumThreshold: 0.8,
      totalSteps: 14,
      batchSize: 120,
      evalInterval: 14,
      backend: 'cpu',
      thermalMode: 'turbo',
      imitationTeacher: 'cfop',
      reward: REWARD_PRESETS['balanced-pbrs'].config,
      neural: { ...DEFAULT_NEURAL_CONFIG },
      tree: { ...DEFAULT_TREE_CONFIG, numTrees: 14, maxDepth: 8 },
      search: { ...DEFAULT_SEARCH_CONFIG, strategy: 'beam', beamWidth: 24, maxDepth: 6 },
    };

    const { model, meta } = await runTrainingLoop(config, {
      onProgress: () => {},
    });
    const blob = await model.serialize();
    model.dispose();

    let notifications = 0;
    const unsub = solverRegistry.subscribe(() => {
      notifications++;
    });

    registerUserMlModel(meta, blob);
    expect(notifications).toBe(1);

    const registered = solverRegistry.get(meta.id);
    expect(registered).toBeDefined();
    expect(registered?.category).toBe('user-ml');

    // Already-solved fast path
    const solvedRes = await registered!.solve(createSolvedCube());
    expect(solvedRes.allMoves).toEqual([]);

    // Real depth-2 scramble solve through SolverPlugin
    const scramble: MoveNotation[] = ['R', 'U'];
    const scrambled = applyMoves(createSolvedCube(), scramble);
    const res = await registered!.solve(scrambled);

    expect(res.allMoves.length).toBeGreaterThan(0);
    expect(res.steps.length).toBeGreaterThan(0);
    expect(isCubeSolved(applyMoves(scrambled, res.allMoves))).toBe(true);

    unregisterUserMlModel(meta.id);
    expect(solverRegistry.get(meta.id)).toBeUndefined();
    expect(notifications).toBe(2);
    unsub();
  });
});
