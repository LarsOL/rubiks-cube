import { FaceletArray } from '../../core/cubeEngine';
import { deserializeClassicalModel } from '../models/classicalModels';
import { createNeuralModel, deserializeNeuralModel, resumeNeuralModel } from '../models/neuralModel';
import { TrainableModel } from '../models/types';
import { searchSolution } from '../search';
import { runTrainingLoop } from '../trainers/runTraining';
import {
  isNeuralFamily,
  ModelArtifactMeta,
  SearchConfig,
  SearchResult,
  TrainingConfig,
  TrainingProgressSnapshot,
} from '../types';

type WorkerInMessage =
  | {
      id: number;
      type: 'start-training';
      config: TrainingConfig;
      resumeFrom?: { meta: ModelArtifactMeta; blob: ArrayBuffer };
    }
  | { id: number; type: 'pause-training' }
  | { id: number; type: 'resume-training' }
  | { id: number; type: 'stop-training' }
  | { id: number; type: 'solve-active'; facelets: Uint8Array; search: SearchConfig }
  | {
      id: number;
      type: 'solve-model';
      meta: ModelArtifactMeta;
      blob: ArrayBuffer;
      facelets: Uint8Array;
      search: SearchConfig;
    };

type WorkerOutMessage =
  | { type: 'progress'; snapshot: TrainingProgressSnapshot }
  | { type: 'checkpoint'; meta: ModelArtifactMeta; blob: ArrayBuffer; step: number }
  | {
      id: number;
      type: 'training-complete';
      ok: true;
      meta: ModelArtifactMeta;
      blob: ArrayBuffer;
      progress: TrainingProgressSnapshot;
    }
  | { id: number; type: 'solve-result'; ok: true; result: SearchResult }
  | { id: number; type: 'ack'; ok: true }
  | { id: number; type: 'error'; ok: false; error: string };

let paused = false;
let stopped = false;
let isTrainingActive = false;
let lastProgressSnapshot: TrainingProgressSnapshot | null = null;
let activeModel: TrainableModel | null = null;

// Cache last deserialized saved/pretrained model so consecutive Hints / Solves are instant!
let cachedSolverId: string | null = null;
let cachedSolverModel: TrainableModel | null = null;

self.onmessage = async (event: MessageEvent<WorkerInMessage>) => {
  const msg = event.data;

  try {
    if (msg.type === 'pause-training') {
      paused = true;
      if (isTrainingActive && lastProgressSnapshot) {
        const snap: TrainingProgressSnapshot = { ...lastProgressSnapshot, status: 'paused' };
        lastProgressSnapshot = snap;
        self.postMessage({ type: 'progress', snapshot: snap } satisfies WorkerOutMessage);
      }
      self.postMessage({ id: msg.id, type: 'ack', ok: true } satisfies WorkerOutMessage);
      return;
    }

    if (msg.type === 'resume-training') {
      paused = false;
      if (isTrainingActive && lastProgressSnapshot) {
        const snap: TrainingProgressSnapshot = { ...lastProgressSnapshot, status: 'training' };
        lastProgressSnapshot = snap;
        self.postMessage({ type: 'progress', snapshot: snap } satisfies WorkerOutMessage);
      }
      self.postMessage({ id: msg.id, type: 'ack', ok: true } satisfies WorkerOutMessage);
      return;
    }

    if (msg.type === 'stop-training') {
      stopped = true;
      paused = false;
      if (isTrainingActive && lastProgressSnapshot) {
        const snap: TrainingProgressSnapshot = { ...lastProgressSnapshot, status: 'stopped' };
        lastProgressSnapshot = snap;
        self.postMessage({ type: 'progress', snapshot: snap } satisfies WorkerOutMessage);
      }
      self.postMessage({ id: msg.id, type: 'ack', ok: true } satisfies WorkerOutMessage);
      return;
    }

    if (msg.type === 'start-training') {
      paused = false;
      stopped = false;
      isTrainingActive = true;
      lastProgressSnapshot = null;
      if (activeModel) {
        activeModel.dispose();
        activeModel = null;
      }

      let lastPush = 0;
      let outcome;
      const resumeFrom = msg.resumeFrom;
      try {
        outcome = await runTrainingLoop(msg.config, {
          isPaused: () => paused,
          isStopped: () => stopped,
          initialCurriculumDepth: resumeFrom?.meta.maxDepthTrained,
          initialEvalByDepth: resumeFrom?.meta.evalByDepth,
          createModel: resumeFrom
            ? async (cfg, mode) => {
                if (isNeuralFamily(resumeFrom.meta.modelFamily)) {
                  const res = await resumeNeuralModel(cfg, mode, resumeFrom.meta, resumeFrom.blob);
                  activeModel = res.model;
                  return res;
                }
                const classical = deserializeClassicalModel(resumeFrom.meta, resumeFrom.blob);
                activeModel = classical;
                return { model: classical, backendName: 'CPU (TypedArray)' };
              }
            : isNeuralFamily(msg.config.modelFamily)
              ? async (cfg, mode) => {
                  const res = await createNeuralModel(cfg, mode);
                  activeModel = res.model;
                  return res;
                }
              : undefined,
          onCheckpoint: (meta, blob, step) => {
            const msgOut: WorkerOutMessage = { type: 'checkpoint', meta, blob, step };
            (self as unknown as Worker).postMessage(msgOut, [blob]);
          },
          onProgress: (snapshot) => {
            lastProgressSnapshot = snapshot;
            const now = performance.now();
            if (
              now - lastPush >= 120 ||
              snapshot.status !== 'training' ||
              snapshot.currentStep === snapshot.totalSteps
            ) {
              lastPush = now;
              self.postMessage({ type: 'progress', snapshot } satisfies WorkerOutMessage);
            }
          },
        });
      } finally {
        isTrainingActive = false;
      }

      activeModel = outcome.model;
      const blob = await outcome.model.serialize();
      outcome.meta.sizeBytes = blob.byteLength;

      const response: WorkerOutMessage = {
        id: msg.id,
        type: 'training-complete',
        ok: true,
        meta: outcome.meta,
        blob,
        progress: outcome.progress,
      };
      // Transfer binary buffer zero-copy!
      (self as unknown as Worker).postMessage(response, [blob]);
      return;
    }

    if (msg.type === 'solve-active') {
      if (!activeModel) {
        throw new Error('No trained model checkpoint loaded in worker yet.');
      }
      const result = await searchSolution(
        msg.facelets as FaceletArray,
        activeModel,
        msg.search
      );
      self.postMessage({ id: msg.id, type: 'solve-result', ok: true, result } satisfies WorkerOutMessage);
      return;
    }

    if (msg.type === 'solve-model') {
      if (cachedSolverId !== msg.meta.id || !cachedSolverModel) {
        if (cachedSolverModel) {
          cachedSolverModel.dispose();
          cachedSolverModel = null;
        }
        if (isNeuralFamily(msg.meta.modelFamily)) {
          const { model } = await deserializeNeuralModel(msg.meta, msg.blob, 'auto');
          cachedSolverModel = model;
        } else {
          cachedSolverModel = deserializeClassicalModel(msg.meta, msg.blob);
        }
        cachedSolverId = msg.meta.id;
      }

      const result = await searchSolution(
        msg.facelets as FaceletArray,
        cachedSolverModel,
        msg.search
      );
      self.postMessage({ id: msg.id, type: 'solve-result', ok: true, result } satisfies WorkerOutMessage);
      return;
    }
  } catch (err) {
    self.postMessage({
      id: msg.id,
      type: 'error',
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    } satisfies WorkerOutMessage);
  }
};
