import {
  applyFaceletMoveByIndex,
  FaceletArray,
  faceletsToCubeState,
  getActionMoves,
  getInverseActionIndex,
  isFaceletsSolved,
  parseMove,
} from '../../core/cubeEngine';
import { cfopSolver } from '../../solvers/cfopSolver';
import { kociembaSolver } from '../../solvers/kociembaSolver';
import { createRng, generateEvalSuite, generateScrambleTrajectory } from '../env';
import { createClassicalModel } from '../models/classicalModels';
import { ModelOutputMode, TrainableModel } from '../models/types';
import { computeTransitionReward } from '../reward';
import { searchSolution } from '../search';
import {
  BackendBenchmarkResult,
  CalibrationPoint,
  DepthEvalResult,
  isNeuralFamily,
  ModelArtifactMeta,
  TrainingConfig,
  TrainingMetricPoint,
  TrainingProgressSnapshot,
} from '../types';

export interface TrainingCallbacks {
  onProgress?: (snapshot: TrainingProgressSnapshot) => void;
  isPaused?: () => boolean;
  isStopped?: () => boolean;
  /** Optional starting curriculum depth when continuing from a saved checkpoint */
  initialCurriculumDepth?: number;
  /** Optional prior per-depth eval results to seed the chart when continuing */
  initialEvalByDepth?: DepthEvalResult[];
  /** Optional periodic auto-checkpoint interval in steps (defaults to 10,000 for runs >= 10,000 steps) */
  checkpointInterval?: number;
  /** Invoked periodically with serialized weights so long runs can auto-save to IndexedDB */
  onCheckpoint?: (meta: ModelArtifactMeta, blob: ArrayBuffer, step: number) => void;
  /** Optional custom model factory (used to inject TF.js neural models lazily!) */
  createModel?: (config: TrainingConfig, outputMode: ModelOutputMode) => Promise<{
    model: TrainableModel;
    backendName: string;
    backendBenchmarks?: BackendBenchmarkResult[];
  }>;
}

export interface TrainingOutcome {
  model: TrainableModel;
  meta: ModelArtifactMeta;
  progress: TrainingProgressSnapshot;
}

function resolveOutputMode(config: TrainingConfig): ModelOutputMode {
  if (config.modelFamily === 'gbdt') return 'value';
  if (config.paradigm === 'adi') return 'value';
  if (config.paradigm === 'dqn') return 'policy';
  return 'policy';
}

function getThermalYieldMs(mode: TrainingConfig['thermalMode']): number {
  if (mode === 'eco') return 35;
  if (mode === 'balanced') return 8;
  return 0;
}

/**
 * Adaptive evaluation cadence when Auto-Curriculum is enabled so large runs
 * (e.g. 200k steps with evalInterval=1000) don't waste thousands of steps on trivial depths:
 * - d <= 5: every 10 steps (capped by baseEvalInterval)
 * - d <= 7: every 60 steps
 * - d <= 9: every 150 steps
 * - d >= 10: full baseEvalInterval
 */
export function getEffectiveEvalInterval(
  baseEvalInterval: number,
  curriculumDepth: number,
  curriculumAutoAdvance: boolean
): number {
  if (!curriculumAutoAdvance) return baseEvalInterval;
  if (curriculumDepth <= 5) return Math.min(baseEvalInterval, 10);
  if (curriculumDepth <= 7) return Math.min(baseEvalInterval, 60);
  if (curriculumDepth <= 9) return Math.min(baseEvalInterval, 150);
  return baseEvalInterval;
}

/**
 * Smooth cosine learning-rate decay from baseLr (step 1) down to baseLr * minLrRatio (final step).
 */
export function computeCosineLearningRate(
  baseLr: number,
  step: number,
  totalSteps: number,
  minLrRatio = 0.1
): number {
  if (totalSteps <= 1) return baseLr;
  const t = Math.min(1, Math.max(0, (step - 1) / (totalSteps - 1)));
  const minLr = baseLr * minLrRatio;
  return minLr + 0.5 * (baseLr - minLr) * (1 + Math.cos(Math.PI * t));
}

/**
 * Selects trajectory indices biased toward harder depths when curriculumDepth > 5:
 * keeps 100% of the upper ~55% of the trajectory and ~25% of shallow prefix states
 * as anti-forgetting replay.
 */
export function selectBiasedTrajectoryIndices(
  trajLength: number,
  rng: () => number
): number[] {
  const out: number[] = [];
  if (trajLength <= 5) {
    for (let k = 0; k < trajLength; k++) out.push(k);
    return out;
  }
  const hardCutoff = Math.floor(trajLength * 0.45);
  for (let k = 0; k < trajLength; k++) {
    if (k >= hardCutoff || rng() < 0.25) {
      out.push(k);
    }
  }
  return out;
}

async function yieldThread(ms: number) {
  await new Promise((r) => setTimeout(r, ms));
}

/**
 * Runs a full configurable training loop across EfficientCube, DeepCubeA (ADI),
 * Double DQN, or Imitation Learning for both Classical TypedArray models and TF.js NNs.
 */
export async function runTrainingLoop(
  config: TrainingConfig,
  callbacks: TrainingCallbacks
): Promise<TrainingOutcome> {
  const startTime = performance.now();
  const outputMode = resolveOutputMode(config);
  const rng = createRng(Date.now() & 0xfffffff);

  let model: TrainableModel;
  let activeBackend = 'CPU (TypedArray)';
  let backendBenchmarks: BackendBenchmarkResult[] | undefined;

  if (callbacks.createModel) {
    const created = await callbacks.createModel(config, outputMode);
    model = created.model;
    activeBackend = created.backendName;
    backendBenchmarks = created.backendBenchmarks;
  } else if (!isNeuralFamily(config.modelFamily)) {
    model = createClassicalModel(
      config.modelFamily as 'linear' | 'random-forest' | 'extra-trees' | 'gbdt',
      config.encoding,
      config.actionSpace,
      outputMode,
      config.tree
    );
  } else {
    throw new Error(`Neural family "${config.modelFamily}" requires a neural model factory`);
  }

  const evalMaxDepth = Math.max(1, config.maxScrambleDepth);
  const evalPerDepth = evalMaxDepth > 6 ? 6 : 8;
  const evalSuite = generateEvalSuite(evalMaxDepth, evalPerDepth, config.actionSpace, 202612);
  const history: TrainingMetricPoint[] = [];
  let evalByDepth: DepthEvalResult[] = callbacks.initialEvalByDepth
    ? [...callbacks.initialEvalByDepth]
    : [];
  let calibration: CalibrationPoint[] = [];

  let curriculumDepth = config.curriculumAutoAdvance
    ? Math.min(
        config.maxScrambleDepth,
        Math.max(2, callbacks.initialCurriculumDepth ?? 2)
      )
    : config.maxScrambleDepth;

  const progress: TrainingProgressSnapshot = {
    status: 'training',
    activeBackend,
    backendBenchmarks,
    currentStep: 0,
    totalSteps: config.totalSteps,
    curriculumDepth,
    elapsedMs: 0,
    stepsPerSec: 0,
    paramCount: model.getParamCount(),
    history,
    evalByDepth,
    calibration,
    featureImportances: [],
  };

  callbacks.onProgress?.({ ...progress });

  // Simple circular replay buffer for Double DQN
  interface Transition {
    s: FaceletArray;
    a: number;
    r: number;
    sNext: FaceletArray;
    done: boolean;
  }
  const replay: Transition[] = [];
  const maxReplay = 25000;
  let replayWriteIdx = 0;

  let lastYieldAt = performance.now();
  const maybeYieldMacrotask = async (minDelayMs: number) => {
    const now = performance.now();
    if (minDelayMs > 0) {
      await yieldThread(minDelayMs);
      lastYieldAt = performance.now();
    } else if (now - lastYieldAt >= 12) {
      await yieldThread(0);
      lastYieldAt = performance.now();
    }
  };

  const actionMoves = getActionMoves(config.actionSpace);
  const moveToIdx = new Map<string, number>();
  actionMoves.forEach((m, i) => moveToIdx.set(m, i));

  const emitProgress = () => {
    callbacks.onProgress?.({
      ...progress,
      history: [...history],
      evalByDepth: [...evalByDepth],
      calibration: [...calibration],
      featureImportances: [...progress.featureImportances],
    });
  };

  let totalEvalMs = 0;
  let totalPausedMs = 0;

  const waitWhilePaused = async (): Promise<boolean> => {
    if (callbacks.isStopped?.()) return true;
    if (!callbacks.isPaused?.()) return false;

    const pauseStart = performance.now();
    progress.status = 'paused';
    emitProgress();

    while (callbacks.isPaused?.() && !callbacks.isStopped?.()) {
      await yieldThread(60);
    }

    totalPausedMs += performance.now() - pauseStart;
    if (callbacks.isStopped?.()) return true;

    progress.status = 'training';
    emitProgress();
    return false;
  };

  const runEval = async (fullSweep: boolean) => {
    const results: DepthEvalResult[] = [];
    const calPoints: CalibrationPoint[] = [];
    const frontierOnly = !fullSweep && config.curriculumAutoAdvance;
    const isInitialFrontierEval = frontierOnly && evalByDepth.length === 0;

    for (const bucket of evalSuite) {
      if (frontierOnly) {
        const shouldEvalBucket = isInitialFrontierEval
          ? bucket.depth <= curriculumDepth
          : bucket.depth === curriculumDepth;
        if (!shouldEvalBucket) continue;
      } else if (bucket.depth > Math.max(curriculumDepth + 1, 2)) {
        continue;
      }
      if (await waitWhilePaused()) return;
      let solvedCount = 0;
      let moveSum = 0;

      // Calibration check if model supports value prediction
      if (model.predictValueBatch) {
        const preds = await model.predictValueBatch(bucket.cubes);
        for (let i = 0; i < preds.length; i++) {
          calPoints.push({
            trueDepth: bucket.depth,
            predictedDistance: Number(preds[i].toFixed(2)),
          });
        }
      }

      for (const cube of bucket.cubes) {
        if (await waitWhilePaused()) return;
        const evalBeamCap = bucket.depth > 10 ? 192 : bucket.depth > 6 ? 64 : 24;
        const evalNodeCap =
          bucket.depth > 10 ? bucket.depth * 600 : Math.max(400, bucket.depth * 180);
        const evalTimeCap =
          bucket.depth > 10 ? bucket.depth * 150 : Math.max(180, bucket.depth * 70);
        const res = await searchSolution(cube, model, {
          ...config.search,
          beamWidth: Math.min(config.search.beamWidth, evalBeamCap),
          maxDepth: Math.max(bucket.depth + 4, 6),
          maxNodes: Math.min(config.search.maxNodes, evalNodeCap),
          maxTimeMs: Math.min(config.search.maxTimeMs, evalTimeCap),
        });
        if (res.solved) {
          solvedCount++;
          moveSum += res.moves.length;
        }
        // Yield periodically so Worker pause/stop messages drain immediately during eval
        await maybeYieldMacrotask(0);
      }

      results.push({
        depth: bucket.depth,
        solvedCount,
        totalCount: bucket.cubes.length,
        solveRate: solvedCount / bucket.cubes.length,
        avgMoves: solvedCount > 0 ? Number((moveSum / solvedCount).toFixed(2)) : 0,
      });
    }

    if (frontierOnly) {
      const merged = new Map<number, DepthEvalResult>();
      for (const prev of evalByDepth) merged.set(prev.depth, prev);
      for (const next of results) merged.set(next.depth, next);
      evalByDepth = Array.from(merged.values()).sort((a, b) => a.depth - b.depth);
      if (calPoints.length > 0) {
        const updatedDepths = new Set(calPoints.map((c) => c.trueDepth));
        calibration = [
          ...calibration.filter((c) => !updatedDepths.has(c.trueDepth)),
          ...calPoints,
        ];
      }
    } else {
      evalByDepth = results;
      calibration = calPoints;
    }

    // Curriculum auto-advancement
    if (config.curriculumAutoAdvance && curriculumDepth < config.maxScrambleDepth) {
      const curBucket = results.find((r) => r.depth === curriculumDepth);
      if (curBucket && curBucket.solveRate >= config.curriculumThreshold) {
        curriculumDepth = Math.min(config.maxScrambleDepth, curriculumDepth + 1);
      }
    }
  };

  const runId = `user-${config.modelFamily}-${Date.now()}`;
  const autoCheckpointId = `${runId}-autosave`;
  const effectiveCheckpointInterval =
    callbacks.checkpointInterval ?? (config.totalSteps >= 10000 ? 10000 : 0);

  const buildMeta = (id: string, name: string, sizeBytes: number): ModelArtifactMeta => ({
    version: 1,
    id,
    name,
    source: 'user',
    description: `Trained via ${config.paradigm.toUpperCase()} (${config.modelFamily}, ${config.encoding}) up to depth ${curriculumDepth}.`,
    paradigm: config.paradigm,
    modelFamily: config.modelFamily,
    encoding: config.encoding,
    actionSpace: config.actionSpace,
    quantization: model.quantization,
    paramCount: model.getParamCount(),
    sizeBytes,
    maxDepthTrained: curriculumDepth,
    rewardConfig: config.reward,
    neuralConfig: isNeuralFamily(config.modelFamily) ? config.neural : undefined,
    treeConfig: !isNeuralFamily(config.modelFamily) ? config.tree : undefined,
    defaultSearch: config.search,
    evalByDepth: [...evalByDepth],
    lossHistory: [...history],
    featureImportances: [...progress.featureImportances],
    createdAt: Date.now(),
  });

  const LOSS_READBACK_INTERVAL = 20;
  let stepsSinceLastEval = 0;
  let wasStopped = false;
  for (let step = 1; step <= config.totalSteps; step++) {
    stepsSinceLastEval++;
    // Yield on a short time budget so Worker pause/stop messages drain without stalling fast steps
    await maybeYieldMacrotask(0);
    if (await waitWhilePaused()) {
      wasStopped = true;
      break;
    }
    progress.status = 'training';

    const readLoss =
      step === 1 || step % LOSS_READBACK_INTERVAL === 0 || step === config.totalSteps;

    // Smooth cosine LR decay on neural models (updated every readLoss interval with zero overhead)
    if (readLoss && isNeuralFamily(config.modelFamily) && model.setLearningRate) {
      const nextLr = computeCosineLearningRate(config.neural.learningRate, step, config.totalSteps);
      model.setLearningRate(nextLr);
      progress.currentLr = nextLr;
    }

    let loss = 0;
    let avgReward: number | undefined;

    if (config.paradigm === 'efficientcube' && model.trainPolicyBatch) {
      // Self-supervised reverse-scramble classification (EfficientCube) with hard-depth-biased sampling
      const states: FaceletArray[] = [];
      const targets = new Int32Array(config.batchSize);
      let idx = 0;
      while (idx < config.batchSize) {
        const traj = generateScrambleTrajectory(curriculumDepth, config.actionSpace, rng);
        const picked = selectBiasedTrajectoryIndices(traj.length, rng);
        for (let p = 0; p < picked.length && idx < config.batchSize; p++) {
          const item = traj[picked[p]];
          states.push(item.state);
          targets[idx++] = item.inverseMoveIdx;
        }
      }
      loss = await model.trainPolicyBatch(states, targets, { readLoss });
    } else if (
      config.paradigm === 'adi' ||
      (config.paradigm !== 'dqn' && config.paradigm !== 'imitation' && !model.trainPolicyBatch)
    ) {
      // DeepCubeA Autodidactic Value Iteration (1-step Bellman lookahead) with hard-depth-biased sampling
      const states: FaceletArray[] = [];
      const depths: number[] = [];
      while (states.length < config.batchSize) {
        const traj = generateScrambleTrajectory(curriculumDepth, config.actionSpace, rng);
        const picked = selectBiasedTrajectoryIndices(traj.length, rng);
        for (let p = 0; p < picked.length && states.length < config.batchSize; p++) {
          const item = traj[picked[p]];
          states.push(item.state);
          depths.push(item.depth);
        }
      }

      // Compute 1-step Bellman target cost-to-go V*(s) = min_a [1 + V(s')] (0 if s' solved!)
      const allNeighbors: FaceletArray[] = [];
      const neighborSolved: boolean[] = [];
      const buf = new Uint8Array(54);

      for (let i = 0; i < states.length; i++) {
        const s = states[i];
        for (let a = 0; a < config.actionSpace; a++) {
          applyFaceletMoveByIndex(s, a, config.actionSpace, buf);
          const solved = isFaceletsSolved(buf);
          neighborSolved.push(solved);
          allNeighbors.push(new Uint8Array(buf));
        }
      }

      const neighborVals =
        step === 1 || !model.predictValueBatch
          ? new Float32Array(allNeighbors.length).fill(curriculumDepth)
          : await model.predictValueBatch(allNeighbors);

      const targetValues = new Float32Array(states.length);
      let rewardSum = 0;

      for (let i = 0; i < states.length; i++) {
        let minCost = Infinity;
        let maxR = -Infinity;
        const base = i * config.actionSpace;

        for (let a = 0; a < config.actionSpace; a++) {
          const solved = neighborSolved[base + a];
          const stepCost = solved ? 1 : 1 + neighborVals[base + a];
          if (stepCost < minCost) minCost = stepCost;

          const r = computeTransitionReward(
            states[i],
            a,
            allNeighbors[base + a],
            -1,
            config.actionSpace,
            config.reward
          );
          if (r > maxR) maxR = r;
        }
        // Blend Bellman lookahead with depth upper bound on early steps for rock-solid convergence
        targetValues[i] = step <= 3 ? Math.min(minCost, depths[i]) : minCost;
        rewardSum += maxR;
      }

      avgReward = rewardSum / states.length;
      if (model.trainValueBatch) {
        loss = await model.trainValueBatch(states, targetValues, { readLoss });
      }
    } else if (config.paradigm === 'dqn' && model.trainQBatch && model.predictQBatch) {
      // Reward-Driven Double DQN with epsilon-greedy curriculum episodes & replay buffer
      const eps = Math.max(0.1, 0.85 * (1 - step / config.totalSteps));
      // Lockstep-batched parallel episode rollouts (1 batched predictQBatch per timestep instead of per episode)
      const episodesPerStep = 8;
      let rewardAccum = 0;
      let transitionsAdded = 0;

      interface ActiveEpisode {
        s: FaceletArray;
        prevA: number;
        maxSteps: number;
        t: number;
        done: boolean;
      }

      const episodes: ActiveEpisode[] = [];
      let maxHorizon = 0;
      for (let ep = 0; ep < episodesPerStep; ep++) {
        const d = 1 + Math.floor(rng() * curriculumDepth);
        const traj = generateScrambleTrajectory(d, config.actionSpace, rng);
        const maxSteps = Math.max(4, d * 2);
        if (maxSteps > maxHorizon) maxHorizon = maxSteps;
        episodes.push({
          s: traj[d - 1].state,
          prevA: -1,
          maxSteps,
          t: 0,
          done: false,
        });
      }

      for (let t = 0; t < maxHorizon; t++) {
        const chosenActions = new Int32Array(episodesPerStep).fill(-1);
        const greedyEpIndices: number[] = [];
        const greedyStates: FaceletArray[] = [];

        for (let ep = 0; ep < episodesPerStep; ep++) {
          const e = episodes[ep];
          if (e.done || e.t >= e.maxSteps) continue;
          if (rng() < eps) {
            chosenActions[ep] = Math.floor(rng() * config.actionSpace);
          } else {
            greedyEpIndices.push(ep);
            greedyStates.push(e.s);
          }
        }

        if (greedyStates.length > 0) {
          const qBatch = await model.predictQBatch(greedyStates);
          for (let i = 0; i < greedyEpIndices.length; i++) {
            const qVals = qBatch[i];
            let bestA = 0;
            let bestQ = -Infinity;
            for (let k = 0; k < config.actionSpace; k++) {
              if (qVals[k] > bestQ) {
                bestQ = qVals[k];
                bestA = k;
              }
            }
            chosenActions[greedyEpIndices[i]] = bestA;
          }
        }

        let anyActive = false;
        for (let ep = 0; ep < episodesPerStep; ep++) {
          const a = chosenActions[ep];
          if (a < 0) continue;
          const e = episodes[ep];
          const sNext = applyFaceletMoveByIndex(e.s, a, config.actionSpace);
          const done = isFaceletsSolved(sNext);
          const r = computeTransitionReward(e.s, a, sNext, e.prevA, config.actionSpace, config.reward);

          const tr: Transition = { s: e.s, a, r, sNext, done };
          if (replay.length < maxReplay) {
            replay.push(tr);
          } else {
            replay[replayWriteIdx] = tr;
            replayWriteIdx = (replayWriteIdx + 1) % maxReplay;
          }
          rewardAccum += r;
          transitionsAdded++;

          e.s = sNext;
          e.prevA = a;
          e.t++;
          e.done = done;
          if (!done && e.t < e.maxSteps) anyActive = true;
        }

        if (!anyActive) break;
      }

      avgReward = transitionsAdded > 0 ? rewardAccum / transitionsAdded : 0;

      const batchN = Math.min(config.batchSize, replay.length);
      const batchStates: FaceletArray[] = [];
      const batchNext: FaceletArray[] = [];
      const batchActions = new Int32Array(batchN);
      const batchRewards = new Float32Array(batchN);
      const batchDone: boolean[] = [];

      for (let i = 0; i < batchN; i++) {
        const tr = replay[Math.floor(rng() * replay.length)];
        batchStates.push(tr.s);
        batchNext.push(tr.sNext);
        batchActions[i] = tr.a;
        batchRewards[i] = tr.r;
        batchDone.push(tr.done);
      }

      const nextQList = await model.predictQBatch(batchNext);
      const targetQ = new Float32Array(batchN);
      for (let i = 0; i < batchN; i++) {
        if (batchDone[i]) {
          targetQ[i] = batchRewards[i];
        } else {
          let maxNext = -Infinity;
          const nq = nextQList[i];
          for (let k = 0; k < config.actionSpace; k++) {
            if (nq[k] > maxNext) maxNext = nq[k];
          }
          targetQ[i] = batchRewards[i] + config.reward.gamma * maxNext;
        }
      }

      loss = await model.trainQBatch(batchStates, batchActions, targetQ, { readLoss });
    } else if (config.paradigm === 'imitation' && model.trainPolicyBatch) {
      // Teacher-Student Imitation Learning (CFOP or Kociemba teacher trajectories!)
      const teacher = config.imitationTeacher === 'kociemba' ? kociembaSolver : cfopSolver;
      const states: FaceletArray[] = [];
      const targets: number[] = [];

      while (states.length < config.batchSize) {
        const d = 1 + Math.floor(rng() * curriculumDepth);
        const traj = generateScrambleTrajectory(d, config.actionSpace, rng);
        const startFacelets = traj[d - 1].state;
        const sol = await teacher.solve(faceletsToCubeState(startFacelets));

        let cur = startFacelets;
        for (const move of sol.allMoves) {
          if (states.length >= config.batchSize) break;
          const parsed = parseMove(move);
          // Expand double moves into two QTM moves when actionSpace === 12
          const atomic =
            config.actionSpace === 12 && parsed.isDouble
              ? [parsed.face, parsed.face]
              : [move];
          for (const am of atomic) {
            const aIdx = moveToIdx.get(am);
            if (aIdx === undefined) continue;
            states.push(cur);
            targets.push(aIdx);
            cur = applyFaceletMoveByIndex(cur, aIdx, config.actionSpace);
            if (states.length >= config.batchSize) break;
          }
        }
      }

      loss = await model.trainPolicyBatch(states, Int32Array.from(targets), { readLoss });
    } else if (model.trainPolicyBatch) {
      // Safe fallback to reverse-scramble policy if DQN selected with tree model
      const states: FaceletArray[] = [];
      const targets = new Int32Array(config.batchSize);
      for (let i = 0; i < config.batchSize; i++) {
        const d = 1 + Math.floor(rng() * curriculumDepth);
        const traj = generateScrambleTrajectory(d, config.actionSpace, rng);
        const last = traj[d - 1];
        states.push(last.state);
        targets[i] = last.inverseMoveIdx;
      }
      loss = await model.trainPolicyBatch(states, targets, { readLoss });
    }

    const elapsedMs = Math.max(1, performance.now() - startTime);
    const activeTrainMs = Math.max(1, elapsedMs - totalEvalMs - totalPausedMs);
    const stepsPerSec = Number(((step / activeTrainMs) * 1000).toFixed(1));
    const effectiveEvalInterval = getEffectiveEvalInterval(
      config.evalInterval,
      curriculumDepth,
      config.curriculumAutoAdvance
    );
    const isEvalStep = stepsSinceLastEval >= effectiveEvalInterval || step === config.totalSteps;

    if (readLoss || isEvalStep) {
      history.push({
        step,
        loss: Number(loss.toFixed(4)),
        avgReward: avgReward !== undefined ? Number(avgReward.toFixed(3)) : undefined,
        curriculumDepth,
        stepsPerSec,
        timestamp: Date.now(),
      });
      // Thin history when very long runs (e.g. 200k steps) exceed 800 points so charts & JSON stay light
      if (history.length > 800) {
        const thinned: TrainingMetricPoint[] = [];
        for (let i = 0; i < history.length - 1; i += 2) {
          thinned.push(history[i]);
        }
        thinned.push(history[history.length - 1]);
        history.length = 0;
        history.push(...thinned);
      }
    }

    if (isEvalStep) {
      if (await waitWhilePaused()) {
        wasStopped = true;
        break;
      }
      const evalStart = performance.now();
      await runEval(step === config.totalSteps);
      totalEvalMs += performance.now() - evalStart;
      stepsSinceLastEval = 0;
      if (callbacks.isStopped?.()) {
        wasStopped = true;
        break;
      }
    }

    progress.currentStep = step;
    progress.curriculumDepth = curriculumDepth;
    progress.elapsedMs = Math.round(elapsedMs);
    progress.stepsPerSec = stepsPerSec;
    progress.paramCount = model.getParamCount();
    progress.evalByDepth = evalByDepth;
    progress.calibration = calibration;
    progress.featureImportances = model.getFeatureImportances?.() ?? [];

    if (readLoss || isEvalStep) {
      emitProgress();
    }

    // Periodic auto-checkpointing on long runs so progress survives accidental refreshes
    if (
      callbacks.onCheckpoint &&
      effectiveCheckpointInterval > 0 &&
      step % effectiveCheckpointInterval === 0 &&
      step < config.totalSteps
    ) {
      const ckptBlob = await model.serialize();
      const baseName = config.name.trim() || `${config.modelFamily} (${config.paradigm})`;
      const ckptMeta = buildMeta(autoCheckpointId, `${baseName} [auto @ ${step}]`, ckptBlob.byteLength);
      callbacks.onCheckpoint(ckptMeta, ckptBlob, step);
    }

    // Yield according to thermal mode (time-budgeted in Turbo mode so Worker pause/stop drain cleanly)
    const yieldMs = getThermalYieldMs(config.thermalMode);
    await maybeYieldMacrotask(yieldMs);
    if (callbacks.isStopped?.()) {
      wasStopped = true;
      break;
    }
  }

  progress.status = wasStopped || callbacks.isStopped?.() ? 'stopped' : 'completed';
  progress.elapsedMs = Math.round(performance.now() - startTime);
  emitProgress();

  const serialized = await model.serialize();
  const finalName = config.name.trim() || `${config.modelFamily} (${config.paradigm})`;
  const meta = buildMeta(runId, finalName, serialized.byteLength);

  // Avoid unused import warning
  void getInverseActionIndex;

  return { model, meta, progress };
}
