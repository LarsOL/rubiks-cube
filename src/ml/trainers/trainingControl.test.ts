import { describe, expect, it } from 'vitest';
import { REWARD_PRESETS } from '../reward';
import {
  DEFAULT_NEURAL_CONFIG,
  DEFAULT_SEARCH_CONFIG,
  DEFAULT_TREE_CONFIG,
  TrainingConfig,
  TrainingProgressSnapshot,
} from '../types';
import {
  computeCosineLearningRate,
  getEffectiveEvalInterval,
  runTrainingLoop,
  selectBiasedTrajectoryIndices,
} from './runTraining';

function makeTurboConfig(totalSteps: number): TrainingConfig {
  return {
    name: 'Control Test Model',
    paradigm: 'efficientcube',
    modelFamily: 'linear',
    encoding: 'cubie-engineered',
    actionSpace: 12,
    maxScrambleDepth: 3,
    curriculumAutoAdvance: false,
    curriculumThreshold: 0.8,
    totalSteps,
    batchSize: 64,
    evalInterval: 10,
    backend: 'cpu',
    thermalMode: 'turbo',
    imitationTeacher: 'cfop',
    reward: REWARD_PRESETS['balanced-pbrs'].config,
    neural: { ...DEFAULT_NEURAL_CONFIG },
    tree: { ...DEFAULT_TREE_CONFIG },
    search: { ...DEFAULT_SEARCH_CONFIG },
  };
}

describe('Training Loop Pause / Resume / Stop Controls (Macrotask Responsiveness)', () => {
  it('pauses and resumes cleanly even in turbo mode when pause arrives as a macrotask', async () => {
    let paused = false;
    let sawPausedStatus = false;
    let stepWhenPaused = -1;

    // Simulate incoming Web Worker postMessage('pause-training') on macrotask queue
    setTimeout(() => {
      paused = true;
    }, 5);

    const outcome = await runTrainingLoop(makeTurboConfig(40), {
      isPaused: () => paused,
      isStopped: () => false,
      onProgress: (snap: TrainingProgressSnapshot) => {
        if (snap.status === 'paused' && !sawPausedStatus) {
          sawPausedStatus = true;
          stepWhenPaused = snap.currentStep;
          // Resume after a short pause
          setTimeout(() => {
            paused = false;
          }, 30);
        }
      },
    });

    outcome.model.dispose();
    expect(sawPausedStatus).toBe(true);
    expect(stepWhenPaused).toBeLessThan(40);
    expect(outcome.progress.status).toBe('completed');
    expect(outcome.progress.currentStep).toBe(40);
  });

  it('stops early in turbo mode when stop arrives as a macrotask and reports stopped status', async () => {
    let stopped = false;

    // Simulate incoming Web Worker postMessage('stop-training') on macrotask queue
    setTimeout(() => {
      stopped = true;
    }, 5);

    const outcome = await runTrainingLoop(makeTurboConfig(80), {
      isPaused: () => false,
      isStopped: () => stopped,
    });

    const blob = await outcome.model.serialize();
    outcome.model.dispose();

    expect(outcome.progress.status).toBe('stopped');
    expect(outcome.progress.currentStep).toBeLessThan(80);
    expect(blob.byteLength).toBeGreaterThan(0);
  });

  it('evaluates and supports curriculum depths beyond 6 when maxScrambleDepth is set to 10', async () => {
    const cfg: TrainingConfig = {
      ...makeTurboConfig(2),
      maxScrambleDepth: 10,
      curriculumAutoAdvance: false,
      evalInterval: 2,
      batchSize: 16,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 4, maxDepth: 12, maxNodes: 80, maxTimeMs: 40 },
    };

    const outcome = await runTrainingLoop(cfg, {});
    outcome.model.dispose();

    const depths = outcome.progress.evalByDepth.map((e) => e.depth);
    expect(depths).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(outcome.progress.curriculumDepth).toBe(10);
  });

  it('batches parallel DQN rollout states instead of calling predictQBatch one state at a time', async () => {
    const rolloutBatchSizes: number[] = [];
    let predictCalls = 0;

    const cfg: TrainingConfig = {
      ...makeTurboConfig(6),
      paradigm: 'dqn',
      modelFamily: 'mlp',
      maxScrambleDepth: 4,
      curriculumAutoAdvance: false,
      batchSize: 16,
      evalInterval: 100, // skip eval so we only measure rollout + targetQ calls
    };

    const outcome = await runTrainingLoop(cfg, {
      createModel: async () => ({
        backendName: 'Mock',
        model: {
          family: 'mlp',
          encoding: 'cubie-engineered',
          actionSpace: 12,
          outputMode: 'policy',
          quantization: 'float16',
          getParamCount: () => 100,
          predictPolicyBatch: async (states) =>
            states.map(() => new Float32Array(12).fill(1 / 12)),
          predictQBatch: async (states) => {
            predictCalls++;
            rolloutBatchSizes.push(states.length);
            return states.map(() => new Float32Array(12).fill(0.1));
          },
          trainQBatch: async () => 0.5,
          serialize: async () => new ArrayBuffer(16),
          dispose: () => {},
        },
      }),
    });

    outcome.model.dispose();
    // With lockstep batched rollouts across parallel episodes (and 1 targetQ call per step),
    // we should see rollout batches > 1 (not exclusively batch size 1) and far fewer total calls
    // than 8 episodes * 8 steps * 6 training steps = 384 calls.
    const maxRolloutBatch = Math.max(...rolloutBatchSizes.filter((n) => n <= 8));
    expect(maxRolloutBatch).toBeGreaterThan(1);
    expect(predictCalls).toBeLessThan(80);
  });

  it('accumulates evalByDepth across curriculum advances without wiping earlier depths', async () => {
    const snapshotsAtEval: number[][] = [];

    const cfg: TrainingConfig = {
      ...makeTurboConfig(6),
      maxScrambleDepth: 5,
      curriculumAutoAdvance: true,
      curriculumThreshold: 0.0, // always advance d=2 -> d=3 -> d=4 on every eval
      evalInterval: 2,
      batchSize: 16,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 4, maxDepth: 6, maxNodes: 60, maxTimeMs: 30 },
    };

    const outcome = await runTrainingLoop(cfg, {
      onProgress: (snap) => {
        if ((snap.currentStep === 2 || snap.currentStep === 4) && snap.evalByDepth.length > 0) {
          snapshotsAtEval.push(snap.evalByDepth.map((e) => e.depth));
        }
      },
    });
    outcome.model.dispose();

    // Step 2 evaluates d=1,2 (advances to 3); step 4 evaluates only d=3 and merges with d=1,2!
    expect(snapshotsAtEval[0]).toEqual([1, 2]);
    expect(snapshotsAtEval[1]).toEqual([1, 2, 3]);
    // Final eval at step 6 runs full sweep up to curriculumDepth + 1
    const finalDepths = outcome.progress.evalByDepth.map((e) => e.depth);
    expect(finalDepths).toEqual([1, 2, 3, 4, 5]);
  });

  it('defers loss readback to step 1, every 20 steps, and the final step', async () => {
    const readLossSteps: number[] = [];
    const deferredSteps: number[] = [];
    let callIdx = 0;

    const cfg: TrainingConfig = {
      ...makeTurboConfig(45),
      evalInterval: 100,
      batchSize: 8,
    };

    const outcome = await runTrainingLoop(cfg, {
      createModel: async () => ({
        backendName: 'Mock',
        model: {
          family: 'mlp',
          encoding: 'cubie-engineered',
          actionSpace: 12,
          outputMode: 'policy',
          quantization: 'float16',
          getParamCount: () => 100,
          predictPolicyBatch: async (states) =>
            states.map(() => new Float32Array(12).fill(1 / 12)),
          trainPolicyBatch: async (_states, _targets, options) => {
            callIdx++;
            if (options?.readLoss === false) {
              deferredSteps.push(callIdx);
            } else {
              readLossSteps.push(callIdx);
            }
            return 1 / callIdx;
          },
          serialize: async () => new ArrayBuffer(16),
          dispose: () => {},
        },
      }),
    });

    outcome.model.dispose();
    expect(readLossSteps).toEqual([1, 20, 40, 45]);
    expect(deferredSteps.length).toBe(41);
    // History should only record sampled readLoss/eval steps so 10k-step runs don't bloat O(N^2)
    expect(outcome.progress.history.map((h) => h.step)).toEqual([1, 20, 40, 45]);
  });

  it('uses an adaptive evalInterval during auto-curriculum (every 10 steps for d<=5) so large runs ramp quickly', async () => {
    // Large run (evalInterval = 1000) with auto-curriculum enabled
    expect(getEffectiveEvalInterval(1000, 1, true)).toBe(10);
    expect(getEffectiveEvalInterval(1000, 5, true)).toBe(10);
    expect(getEffectiveEvalInterval(1000, 6, true)).toBe(60);
    expect(getEffectiveEvalInterval(1000, 7, true)).toBe(60);
    expect(getEffectiveEvalInterval(1000, 8, true)).toBe(150);
    expect(getEffectiveEvalInterval(1000, 9, true)).toBe(150);
    expect(getEffectiveEvalInterval(1000, 10, true)).toBe(1000);
    expect(getEffectiveEvalInterval(1000, 18, true)).toBe(1000);

    // Disabled auto-curriculum or already-smaller evalInterval keeps base interval untouched
    expect(getEffectiveEvalInterval(1000, 2, false)).toBe(1000);
    expect(getEffectiveEvalInterval(4, 2, true)).toBe(4);

    // Even with evalInterval=1000, a 30-step run with curriculumThreshold=0 advances d=2->3->4->5
    const cfg: TrainingConfig = {
      ...makeTurboConfig(30),
      maxScrambleDepth: 10,
      curriculumAutoAdvance: true,
      curriculumThreshold: 0.0,
      evalInterval: 1000,
      batchSize: 8,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 4, maxDepth: 6, maxNodes: 40, maxTimeMs: 20 },
    };

    const outcome = await runTrainingLoop(cfg, {});
    outcome.model.dispose();
    expect(outcome.progress.curriculumDepth).toBeGreaterThanOrEqual(5);
  });

  it('starts from initialCurriculumDepth and preserves prior evalByDepth when continuing training', async () => {
    const cfg: TrainingConfig = {
      ...makeTurboConfig(4),
      maxScrambleDepth: 8,
      curriculumAutoAdvance: true,
      curriculumThreshold: 0.99,
      evalInterval: 100,
      batchSize: 8,
      search: { ...DEFAULT_SEARCH_CONFIG, beamWidth: 4, maxDepth: 8, maxNodes: 40, maxTimeMs: 20 },
    };

    const priorEval = [
      { depth: 1, solvedCount: 8, totalCount: 8, solveRate: 1, avgMoves: 1 },
      { depth: 2, solvedCount: 8, totalCount: 8, solveRate: 1, avgMoves: 2 },
      { depth: 3, solvedCount: 8, totalCount: 8, solveRate: 1, avgMoves: 3 },
      { depth: 4, solvedCount: 7, totalCount: 8, solveRate: 0.875, avgMoves: 4 },
    ];

    let initialSnapshotDepth = -1;
    const outcome = await runTrainingLoop(cfg, {
      initialCurriculumDepth: 5,
      initialEvalByDepth: priorEval,
      onProgress: (snap) => {
        if (initialSnapshotDepth === -1) {
          initialSnapshotDepth = snap.curriculumDepth;
        }
      },
    });
    outcome.model.dispose();

    expect(initialSnapshotDepth).toBe(5);
    expect(outcome.progress.curriculumDepth).toBeGreaterThanOrEqual(5);
    expect(outcome.progress.evalByDepth.map((e) => e.depth)).toContain(1);
    expect(outcome.progress.evalByDepth.map((e) => e.depth)).toContain(5);
  });

  it('anneals learning rate with cosine decay from baseLr to 0.1*baseLr', () => {
    expect(computeCosineLearningRate(0.001, 1, 1000)).toBeCloseTo(0.001, 6);
    expect(computeCosineLearningRate(0.001, 500, 1000)).toBeCloseTo(0.00055, 4);
    expect(computeCosineLearningRate(0.001, 1000, 1000)).toBeCloseTo(0.0001, 6);
  });

  it('biases trajectory sampling toward harder depths when curriculumDepth > 5 while keeping anti-forgetting replay', () => {
    // Shallow depths <= 5 keep all indices
    expect(selectBiasedTrajectoryIndices(4, () => 0.99)).toEqual([0, 1, 2, 3]);

    // Deep trajectory (d=14): upper half (indices 6..13) always kept; shallow prefix sampled at ~25%
    let hardCount = 0;
    let easyCount = 0;
    let seed = 42;
    const rng = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0x100000000;
    };
    for (let trial = 0; trial < 200; trial++) {
      const picked = selectBiasedTrajectoryIndices(14, rng);
      for (const idx of picked) {
        if (idx >= 6) hardCount++;
        else easyCount++;
      }
    }
    const hardRatio = hardCount / (hardCount + easyCount);
    expect(hardRatio).toBeGreaterThan(0.75);
    expect(easyCount).toBeGreaterThan(100); // still keeps shallow replay
  });

  it('emits periodic auto-checkpoints at checkpointInterval with a stable run checkpoint id', async () => {
    const checkpoints: { step: number; id: string; bytes: number }[] = [];
    const cfg: TrainingConfig = {
      ...makeTurboConfig(25),
      evalInterval: 100,
      batchSize: 8,
    };

    const outcome = await runTrainingLoop(cfg, {
      checkpointInterval: 10,
      onCheckpoint: (meta, blob) => {
        checkpoints.push({ step: meta.lossHistory[meta.lossHistory.length - 1]?.step ?? 0, id: meta.id, bytes: blob.byteLength });
      },
    });
    outcome.model.dispose();

    expect(checkpoints.length).toBe(2); // step 10 and step 20 (not final step 25)
    expect(checkpoints[0].id).toBe(checkpoints[1].id);
    expect(checkpoints[0].bytes).toBeGreaterThan(0);
  });
});
