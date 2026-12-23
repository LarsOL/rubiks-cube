import { describe, expect, it } from 'vitest';
import { applyMoves, createSolvedCube, isCubeSolved } from '../../core/cubeEngine';
import { solverRegistry } from '../../solvers/registry';
import { createUserMlSolverPlugin } from '../mlSolverAdapter';
import { REWARD_PRESETS } from '../reward';
import { runTrainingLoop } from '../trainers/runTraining';
import { DEFAULT_NEURAL_CONFIG, DEFAULT_SEARCH_CONFIG, DEFAULT_TREE_CONFIG } from '../types';
import { packModelFile, unpackModelFile } from './modelStore';

describe('ML Model Bundle Export/Import & SolverPlugin Integration', () => {
  it('packs & unpacks portable .cubex-model.bin files and solves via solverRegistry', async () => {
    const outcome = await runTrainingLoop(
      {
        name: 'Registry Test RF',
        paradigm: 'efficientcube',
        modelFamily: 'random-forest',
        encoding: 'cubie-engineered',
        actionSpace: 12,
        maxScrambleDepth: 2,
        curriculumAutoAdvance: false,
        curriculumThreshold: 0.75,
        totalSteps: 14,
        batchSize: 120,
        evalInterval: 14,
        backend: 'cpu',
        thermalMode: 'turbo',
        imitationTeacher: 'cfop',
        reward: REWARD_PRESETS['balanced-pbrs'].config,
        neural: DEFAULT_NEURAL_CONFIG,
        tree: { ...DEFAULT_TREE_CONFIG, numTrees: 14, maxDepth: 8 },
        search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 24, maxDepth: 6, maxNodes: 800 },
      },
      {}
    );

    const rawBlob = await outcome.model.serialize();
    const packedFile = packModelFile(outcome.meta, rawBlob);
    const unpacked = unpackModelFile(packedFile);

    expect(unpacked.meta.id).toBe(outcome.meta.id);
    expect(unpacked.meta.name).toBe('Registry Test RF');
    expect(unpacked.blob.byteLength).toBe(rawBlob.byteLength);

    // Register into solverRegistry like any other solver and run solve()!
    const plugin = createUserMlSolverPlugin(unpacked.meta, async () => unpacked.blob);
    solverRegistry.register(plugin);
    expect(solverRegistry.get(plugin.id)?.category).toBe('user-ml');

    const scrambled = applyMoves(createSolvedCube(), ['R', 'U']);
    const result = await solverRegistry.get(plugin.id)!.solve(scrambled);
    expect(isCubeSolved(applyMoves(scrambled, result.allMoves))).toBe(true);
    expect(result.steps.length).toBeGreaterThan(0);

    solverRegistry.unregister(plugin.id);
  });

  it('rejects tampered or invalid .cubex-model.bin files cleanly', () => {
    expect(() => unpackModelFile(new ArrayBuffer(4))).toThrow();
    expect(() => unpackModelFile(new ArrayBuffer(64))).toThrow();
  });
});
