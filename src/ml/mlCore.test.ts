import { describe, expect, it } from 'vitest';
import {
  applyFaceletMoveByIndex,
  createSolvedFacelets,
  FaceletArray,
  isFaceletsSolved,
} from '../core/cubeEngine';
import { createRng, generateEvalSuite, generateScrambleTrajectory } from './env';
import { encodeFacelets, getFeatureDimension, getFeatureNames } from './features';
import { computeTransitionReward, previewRewardSamples, REWARD_PRESETS } from './reward';
import { ModelEvaluator, searchSolution } from './search';
import {
  DEFAULT_NEURAL_CONFIG,
  getRecommendedTrainingConstants,
  getTrainingSizePreset,
} from './types';

describe('ML Core (features, rewards, curriculum env, batched search)', () => {
  describe('features.ts', () => {
    it('encodes facelet-onehot (288), cubie-engineered (60), and hybrid (348) accurately', () => {
      const solved = createSolvedFacelets();
      const scrambled = applyFaceletMoveByIndex(
        applyFaceletMoveByIndex(solved, 2, 12),
        0,
        12
      );

      expect(getFeatureDimension('facelet-onehot')).toBe(288);
      expect(getFeatureDimension('cubie-engineered')).toBe(60);
      expect(getFeatureDimension('hybrid')).toBe(348);
      expect(getFeatureNames('cubie-engineered')).toHaveLength(60);

      const oneHot = encodeFacelets(solved, 'facelet-onehot');
      expect(oneHot).toHaveLength(288);
      // Exactly 48 ones (one per non-center sticker)
      let sum = 0;
      for (let i = 0; i < oneHot.length; i++) sum += oneHot[i];
      expect(sum).toBe(48);

      const engSolved = encodeFacelets(solved, 'cubie-engineered');
      const engScrambled = encodeFacelets(scrambled, 'cubie-engineered');
      expect(engSolved).toHaveLength(60);
      // Every solved metric on a solved cube equals 1
      for (let i = 0; i < 6; i++) expect(engSolved[i]).toBe(1);
      // Scrambled cube has strictly lower solved face scores
      let solvedAvg = 0;
      let scramAvg = 0;
      for (let i = 0; i < 60; i++) {
        solvedAvg += engSolved[i];
        scramAvg += engScrambled[i];
      }
      expect(scramAvg).toBeLessThan(solvedAvg);

      const hybrid = encodeFacelets(scrambled, 'hybrid');
      expect(hybrid).toHaveLength(348);
    });
  });

  describe('reward.ts', () => {
    it('rewards reaching solved state strongly and penalizes immediate backtracking', () => {
      const solved = createSolvedFacelets();
      const oneAway = applyFaceletMoveByIndex(solved, 2, 12); // R
      const twoAway = applyFaceletMoveByIndex(oneAway, 0, 12); // R U
      const cfg = REWARD_PRESETS['balanced-pbrs'].config;

      // One move away -> Solved (apply R' = idx 3)
      const rSolve = computeTransitionReward(oneAway, 3, solved, 2, 12, cfg);
      // Moving away from solved (R -> R U)
      const rAway = computeTransitionReward(oneAway, 0, twoAway, 2, 12, cfg);
      expect(rSolve).toBeGreaterThan(rAway);
      expect(rSolve).toBeGreaterThan(5);

      // Immediate backtrack (from twoAway after U=0, doing U'=1 back to oneAway) gets backtrack penalty
      const withPenalty = computeTransitionReward(twoAway, 1, oneAway, 0, 12, cfg);
      const noPrevMove = computeTransitionReward(twoAway, 1, oneAway, -1, 12, cfg);
      expect(withPenalty).toBeLessThan(noPrevMove);
    });

    it('generates canonical sample transition previews for every reward preset', () => {
      for (const preset of Object.values(REWARD_PRESETS)) {
        const samples = previewRewardSamples(preset.config);
        expect(samples).toHaveLength(4);
        for (const s of samples) {
          expect(Number.isFinite(s.reward)).toBe(true);
        }
      }
    });
  });

  describe('env.ts', () => {
    it('generates non-backtracking reverse-scramble trajectories and deterministic eval suites', () => {
      const rng = createRng(42);
      const traj = generateScrambleTrajectory(8, 12, rng);
      expect(traj).toHaveLength(8);
      for (let i = 0; i < traj.length; i++) {
        expect(traj[i].depth).toBe(i + 1);
        // Applying inverseMoveIdx to traj[0].state MUST solve depth-1 cube!
        if (i === 0) {
          const back = applyFaceletMoveByIndex(traj[0].state, traj[0].inverseMoveIdx, 12);
          expect(isFaceletsSolved(back)).toBe(true);
        }
      }

      const suiteA = generateEvalSuite(4, 5, 12, 123);
      const suiteB = generateEvalSuite(4, 5, 12, 123);
      expect(suiteA).toHaveLength(4);
      expect(suiteA[2].cubes).toHaveLength(5);
      expect(Array.from(suiteA[2].cubes[0])).toEqual(Array.from(suiteB[2].cubes[0]));
    });
  });

  describe('search.ts (Greedy, Beam Search, Batch Weighted A*)', () => {
    it('solves a 4-move scramble via Beam Search and Weighted A* using a simple heuristic evaluator', async () => {
      const solved = createSolvedFacelets();
      const s1 = applyFaceletMoveByIndex(solved, 0, 12); // U
      const s2 = applyFaceletMoveByIndex(s1, 2, 12); // U R
      const s3 = applyFaceletMoveByIndex(s2, 4, 12); // U R F
      const s4 = applyFaceletMoveByIndex(s3, 6, 12); // U R F D

      // Simple sticker-mismatch heuristic: 0 when solved, higher when scrambled
      const heuristic = (arr: FaceletArray): number => {
        if (isFaceletsSolved(arr)) return 0;
        let mismatches = 0;
        for (let f = 0; f < 6; f++) {
          const c = arr[f * 9 + 4];
          for (let i = 0; i < 9; i++) if (arr[f * 9 + i] !== c) mismatches++;
        }
        return mismatches / 12;
      };

      const evaluator: ModelEvaluator = {
        actionSpace: 12,
        predictValueBatch: async (states) => Float32Array.from(states.map(heuristic)),
        predictPolicyBatch: async (states) =>
          states.map((st) => {
            // 1-step soft preference toward lower mismatch
            const probs = new Float32Array(12);
            const buf = new Uint8Array(54);
            let sum = 0;
            for (let a = 0; a < 12; a++) {
              applyFaceletMoveByIndex(st, a, 12, buf);
              const score = Math.exp(-heuristic(buf) * 2.5);
              probs[a] = score;
              sum += score;
            }
            for (let a = 0; a < 12; a++) probs[a] /= sum;
            return probs;
          }),
      };

      const beamRes = await searchSolution(s4, evaluator, {
        strategy: 'beam',
        beamWidth: 32,
        maxDepth: 8,
        maxNodes: 2000,
        maxTimeMs: 2000,
        astarWeight: 0.8,
      });
      expect(beamRes.solved).toBe(true);
      expect(beamRes.moves.length).toBeLessThanOrEqual(4);

      const astarRes = await searchSolution(s4, evaluator, {
        strategy: 'weighted-astar',
        beamWidth: 32,
        maxDepth: 8,
        maxNodes: 2000,
        maxTimeMs: 2000,
        astarWeight: 0.8,
      });
      expect(astarRes.solved).toBe(true);
      expect(astarRes.moves.length).toBeLessThanOrEqual(4);
    });
  });

  describe('Recommended Training Constants', () => {
    it('selects long-run (1k-5k step) batch sizes, learning rates, depths, and eval intervals per paradigm', () => {
      const ecNn = getRecommendedTrainingConstants('efficientcube', 'resnet-mlp');
      expect(ecNn.totalSteps).toBe(4000);
      expect(ecNn.batchSize).toBe(512);
      expect(ecNn.learningRate).toBeCloseTo(0.0025, 4);
      expect(ecNn.evalInterval).toBe(60);
      expect(ecNn.maxScrambleDepth).toBe(10);

      const adiNn = getRecommendedTrainingConstants('adi', 'resnet-mlp');
      expect(adiNn.totalSteps).toBe(3000);
      expect(adiNn.batchSize).toBe(256);
      expect(adiNn.learningRate).toBeCloseTo(0.002, 4);
      expect(adiNn.evalInterval).toBe(60);
      expect(adiNn.maxScrambleDepth).toBe(10);

      const dqnNn = getRecommendedTrainingConstants('dqn', 'mlp');
      expect(dqnNn.totalSteps).toBe(5000);
      expect(dqnNn.batchSize).toBe(256);
      expect(dqnNn.learningRate).toBeCloseTo(0.0015, 4);
      expect(dqnNn.maxScrambleDepth).toBe(8);

      const rf = getRecommendedTrainingConstants('efficientcube', 'random-forest', 56);
      expect(rf.batchSize).toBe(512);
      expect(rf.totalSteps).toBe(56);
      expect(rf.maxScrambleDepth).toBe(6);

      expect(DEFAULT_NEURAL_CONFIG.useLayerNorm).toBe(false);
    });

    it('provides tuned Small (5-7), Medium (7-10), and Large (10-20 / 200k) training size presets', () => {
      const small = getTrainingSizePreset('small', 'efficientcube', 'resnet-mlp');
      expect(small.maxScrambleDepth).toBe(6);
      expect(small.totalSteps).toBe(1000);
      expect(small.batchSize).toBe(512);
      expect(small.hiddenUnits).toEqual([128, 128]);
      expect(small.residualBlocks).toBe(2);

      const medium = getTrainingSizePreset('medium', 'efficientcube', 'resnet-mlp');
      expect(medium.maxScrambleDepth).toBe(10);
      expect(medium.totalSteps).toBe(5000);
      expect(medium.batchSize).toBe(512);
      expect(medium.hiddenUnits).toEqual([256, 256]);
      expect(medium.residualBlocks).toBe(3);

      const large = getTrainingSizePreset('large', 'efficientcube', 'resnet-mlp');
      expect(large.maxScrambleDepth).toBe(20);
      expect(large.totalSteps).toBe(200000);
      expect(large.batchSize).toBe(1024);
      expect(large.hiddenUnits).toEqual([512, 512]);
      expect(large.residualBlocks).toBe(4);
      expect(large.learningRate).toBeCloseTo(0.001, 4);
      expect(large.beamWidth).toBe(512);
      expect(large.maxDepth).toBe(28);
    });
  });
});
