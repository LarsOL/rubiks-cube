import { create } from 'zustand';
import {
  registerUserMlModel,
  unregisterUserMlModel,
} from './mlSolverAdapter';
import { REWARD_PRESETS } from './reward';
import {
  deleteUserModel,
  listUserModelMetas,
  loadUserModelBlob,
  packModelFile,
  saveUserModel,
  unpackModelFile,
} from './storage/modelStore';
import { fetchPretrainedManifest, loadPretrainedModel } from './storage/pretrainedLoader';
import {
  DEFAULT_NEURAL_CONFIG,
  DEFAULT_SEARCH_CONFIG,
  DEFAULT_TREE_CONFIG,
  getRecommendedTrainingConstants,
  getTrainingSizePreset,
  isNeuralFamily,
  ModelArtifactMeta,
  ModelFamily,
  PretrainedManifestEntry,
  RewardConfig,
  RewardPresetId,
  TrainingConfig,
  TrainingParadigm,
  TrainingProgressSnapshot,
  TrainingSizePreset,
} from './types';
import { mlWorkerClient } from './workers/mlWorkerClient';

const INITIAL_CONSTANTS = getRecommendedTrainingConstants('efficientcube', 'resnet-mlp');

const INITIAL_CONFIG: TrainingConfig = {
  name: 'My EfficientCube ResNet',
  paradigm: 'efficientcube',
  modelFamily: 'resnet-mlp',
  encoding: 'facelet-onehot',
  actionSpace: 12,
  maxScrambleDepth: INITIAL_CONSTANTS.maxScrambleDepth,
  curriculumAutoAdvance: true,
  curriculumThreshold: 0.8,
  totalSteps: INITIAL_CONSTANTS.totalSteps,
  batchSize: INITIAL_CONSTANTS.batchSize,
  evalInterval: INITIAL_CONSTANTS.evalInterval,
  backend: 'auto',
  thermalMode: 'balanced',
  imitationTeacher: 'cfop',
  reward: REWARD_PRESETS['balanced-pbrs'].config,
  neural: { ...DEFAULT_NEURAL_CONFIG, learningRate: INITIAL_CONSTANTS.learningRate },
  tree: { ...DEFAULT_TREE_CONFIG },
  search: { ...DEFAULT_SEARCH_CONFIG },
};

const EMPTY_PROGRESS: TrainingProgressSnapshot = {
  status: 'idle',
  activeBackend: 'Not started',
  currentStep: 0,
  totalSteps: INITIAL_CONFIG.totalSteps,
  curriculumDepth: 2,
  elapsedMs: 0,
  stepsPerSec: 0,
  paramCount: 0,
  history: [],
  evalByDepth: [],
  calibration: [],
  featureImportances: [],
};

interface MlStore {
  isOpen: boolean;
  expanded: boolean;
  activeTab: 'setup' | 'train' | 'models';

  config: TrainingConfig;
  trainingSize: TrainingSizePreset;
  resumeSource: { meta: ModelArtifactMeta; blob: ArrayBuffer } | null;
  progress: TrainingProgressSnapshot;

  lastTrainedMeta: ModelArtifactMeta | null;
  lastTrainedBlob: ArrayBuffer | null;
  lastSavedId: string | null;

  userModels: ModelArtifactMeta[];
  pretrainedModels: PretrainedManifestEntry[];
  statusMessage: string | null;

  openLab: () => void;
  closeLab: () => void;
  toggleLab: () => void;
  toggleExpanded: () => void;
  setActiveTab: (tab: 'setup' | 'train' | 'models') => void;

  updateConfig: (patch: Partial<TrainingConfig>) => void;
  setTrainingSize: (size: TrainingSizePreset) => void;
  prepareContinueFromUserModel: (id: string) => Promise<void>;
  prepareContinueFromPretrained: (id: string) => Promise<void>;
  prepareContinueFromLastTrained: () => void;
  clearResumeSource: () => void;
  setParadigm: (paradigm: TrainingParadigm) => void;
  setModelFamily: (family: ModelFamily) => void;
  setRewardPreset: (presetId: Exclude<RewardPresetId, 'custom'>) => void;
  updateReward: (patch: Partial<RewardConfig>) => void;

  startTraining: () => Promise<void>;
  pauseTraining: () => Promise<void>;
  resumeTraining: () => Promise<void>;
  stopTraining: () => Promise<void>;

  saveTrainedModel: (customName?: string) => Promise<ModelArtifactMeta | null>;
  refreshModels: () => Promise<void>;
  removeUserModel: (id: string) => Promise<void>;
  exportModel: (id: string) => Promise<void>;
  importModel: (file: File) => Promise<void>;
  setStatusMessage: (msg: string | null) => void;
}

let subscribedToWorker = false;
let desiredControl: 'running' | 'paused' | 'stopped' = 'running';

export const useMlStore = create<MlStore>((set, get) => {
  const ensureProgressSubscription = () => {
    if (subscribedToWorker) return;
    subscribedToWorker = true;
    mlWorkerClient.onProgress((snapshot) => {
      // Prevent an in-flight 'training' snapshot from overriding an optimistic Pause/Stop click
      if (snapshot.status === 'training' && desiredControl === 'paused') {
        set({ progress: { ...snapshot, status: 'paused' } });
        return;
      }
      if (snapshot.status === 'training' && desiredControl === 'stopped') {
        set({ progress: { ...snapshot, status: 'stopped' } });
        return;
      }
      set({ progress: snapshot });
    });
    mlWorkerClient.onCheckpoint((meta, blob, step) => {
      void (async () => {
        try {
          await saveUserModel(meta, blob);
          registerUserMlModel(meta, blob);
          await get().refreshModels();
          set({
            statusMessage: `Auto-saved checkpoint at step ${step.toLocaleString()} (d≤${meta.maxDepthTrained}) to IndexedDB.`,
          });
        } catch {
          // Non-fatal: training continues even if IndexedDB quota is full
        }
      })();
    });
  };

  return {
    isOpen: false,
    expanded: false,
    activeTab: 'setup',

    config: INITIAL_CONFIG,
    trainingSize: 'medium',
    resumeSource: null,
    progress: EMPTY_PROGRESS,

    lastTrainedMeta: null,
    lastTrainedBlob: null,
    lastSavedId: null,

    userModels: [],
    pretrainedModels: [],
    statusMessage: null,

    openLab: () => {
      set({ isOpen: true });
      void get().refreshModels();
    },
    closeLab: () => set({ isOpen: false }),
    toggleLab: () => {
      const next = !get().isOpen;
      set({ isOpen: next });
      if (next) void get().refreshModels();
    },
    toggleExpanded: () => set((s) => ({ expanded: !s.expanded })),
    setActiveTab: (tab) => set({ activeTab: tab }),

    updateConfig: (patch) =>
      set((s) => ({
        config: { ...s.config, ...patch },
      })),

    setTrainingSize: (size) =>
      set((s) => {
        const preset = getTrainingSizePreset(
          size,
          s.config.paradigm,
          s.config.modelFamily,
          s.config.tree.numTrees
        );
        const lockArch = Boolean(s.resumeSource);
        return {
          trainingSize: size,
          config: {
            ...s.config,
            maxScrambleDepth: preset.maxScrambleDepth,
            totalSteps: preset.totalSteps,
            batchSize: preset.batchSize,
            evalInterval: preset.evalInterval,
            neural: isNeuralFamily(s.config.modelFamily)
              ? {
                  ...s.config.neural,
                  hiddenUnits: lockArch ? s.config.neural.hiddenUnits : [...preset.hiddenUnits],
                  residualBlocks: lockArch
                    ? s.config.neural.residualBlocks
                    : preset.residualBlocks,
                  learningRate: preset.learningRate,
                }
              : s.config.neural,
            search: {
              ...s.config.search,
              beamWidth: preset.beamWidth,
              maxDepth: preset.maxDepth,
              maxNodes: preset.maxNodes,
              maxTimeMs: preset.maxTimeMs,
            },
          },
        };
      }),

    prepareContinueFromUserModel: async (id) => {
      const meta = get().userModels.find((m) => m.id === id);
      const blob = await loadUserModelBlob(id);
      if (!meta || !blob) {
        set({ statusMessage: 'Could not load saved model weights from IndexedDB.' });
        return;
      }
      const s = get();
      const targetDepth = Math.max(meta.maxDepthTrained + 2, s.config.maxScrambleDepth);
      set({
        activeTab: 'setup',
        resumeSource: { meta, blob },
        statusMessage: `Loaded "${meta.name}" weights (d≤${meta.maxDepthTrained}). Adjust steps/depth/LR and click Continue Training.`,
        config: {
          ...s.config,
          name: meta.name.endsWith('(continued)') ? meta.name : `${meta.name} (continued)`,
          paradigm: meta.paradigm,
          modelFamily: meta.modelFamily,
          encoding: meta.encoding,
          actionSpace: meta.actionSpace,
          maxScrambleDepth: Math.min(20, targetDepth),
          reward: meta.rewardConfig ?? s.config.reward,
          neural: meta.neuralConfig ? { ...meta.neuralConfig } : s.config.neural,
          tree: meta.treeConfig ? { ...meta.treeConfig } : s.config.tree,
          search: meta.defaultSearch ? { ...meta.defaultSearch } : s.config.search,
        },
      });
    },

    prepareContinueFromPretrained: async (id) => {
      const entry = get().pretrainedModels.find((p) => p.id === id);
      if (!entry) return;
      try {
        const { meta, blob } = await loadPretrainedModel(entry);
        const s = get();
        const targetDepth = Math.max(meta.maxDepthTrained + 2, s.config.maxScrambleDepth);
        set({
          activeTab: 'setup',
          resumeSource: { meta, blob },
          statusMessage: `Loaded pretrained "${meta.name}" weights (d≤${meta.maxDepthTrained}). Adjust steps/depth/LR and click Continue Training.`,
          config: {
            ...s.config,
            name: `${meta.name} (fine-tuned)`,
            paradigm: meta.paradigm,
            modelFamily: meta.modelFamily,
            encoding: meta.encoding,
            actionSpace: meta.actionSpace,
            maxScrambleDepth: Math.min(20, targetDepth),
            reward: meta.rewardConfig ?? s.config.reward,
            neural: meta.neuralConfig ? { ...meta.neuralConfig } : s.config.neural,
            tree: meta.treeConfig ? { ...meta.treeConfig } : s.config.tree,
            search: meta.defaultSearch ? { ...meta.defaultSearch } : s.config.search,
          },
        });
      } catch (err) {
        set({
          statusMessage: `Failed to load pretrained weights: ${err instanceof Error ? err.message : String(err)}`,
        });
      }
    },

    prepareContinueFromLastTrained: () => {
      const { lastTrainedMeta, lastTrainedBlob } = get();
      if (!lastTrainedMeta || !lastTrainedBlob) return;
      const s = get();
      const targetDepth = Math.max(lastTrainedMeta.maxDepthTrained + 2, s.config.maxScrambleDepth);
      set({
        activeTab: 'setup',
        resumeSource: { meta: lastTrainedMeta, blob: lastTrainedBlob },
        statusMessage: `Loaded checkpoint "${lastTrainedMeta.name}" (d≤${lastTrainedMeta.maxDepthTrained}). Adjust steps/depth/LR and click Continue Training.`,
        config: {
          ...s.config,
          name: lastTrainedMeta.name,
          paradigm: lastTrainedMeta.paradigm,
          modelFamily: lastTrainedMeta.modelFamily,
          encoding: lastTrainedMeta.encoding,
          actionSpace: lastTrainedMeta.actionSpace,
          maxScrambleDepth: Math.min(20, targetDepth),
          reward: lastTrainedMeta.rewardConfig ?? s.config.reward,
          neural: lastTrainedMeta.neuralConfig
            ? { ...lastTrainedMeta.neuralConfig }
            : s.config.neural,
          tree: lastTrainedMeta.treeConfig ? { ...lastTrainedMeta.treeConfig } : s.config.tree,
          search: lastTrainedMeta.defaultSearch
            ? { ...lastTrainedMeta.defaultSearch }
            : s.config.search,
        },
      });
    },

    clearResumeSource: () =>
      set({
        resumeSource: null,
        statusMessage: null,
      }),

    setParadigm: (paradigm) =>
      set((s) => {
        const nextSearch = {
          ...s.config.search,
          strategy:
            paradigm === 'adi' ? ('weighted-astar' as const) : ('beam' as const),
        };
        const nextFamily: ModelFamily =
          paradigm === 'dqn' && !isNeuralFamily(s.config.modelFamily) && s.config.modelFamily !== 'linear'
            ? 'mlp'
            : s.config.modelFamily;
        const rec = getRecommendedTrainingConstants(paradigm, nextFamily, s.config.tree.numTrees);

        return {
          config: {
            ...s.config,
            paradigm,
            modelFamily: nextFamily,
            maxScrambleDepth: rec.maxScrambleDepth,
            totalSteps: rec.totalSteps,
            batchSize: rec.batchSize,
            evalInterval: rec.evalInterval,
            neural: isNeuralFamily(nextFamily)
              ? { ...s.config.neural, learningRate: rec.learningRate }
              : s.config.neural,
            search: nextSearch,
            name: `My ${paradigm.toUpperCase()} ${nextFamily}`,
          },
        };
      }),

    setModelFamily: (modelFamily) =>
      set((s) => {
        const isNN = isNeuralFamily(modelFamily);
        const encoding = isNN ? 'facelet-onehot' : 'cubie-engineered';
        const paradigm: TrainingParadigm =
          modelFamily === 'gbdt'
            ? 'adi'
            : s.config.paradigm === 'dqn' && !isNN && modelFamily !== 'linear'
              ? 'efficientcube'
              : s.config.paradigm;
        const rec = getRecommendedTrainingConstants(paradigm, modelFamily, s.config.tree.numTrees);

        return {
          resumeSource: null,
          config: {
            ...s.config,
            modelFamily,
            paradigm,
            encoding,
            maxScrambleDepth: rec.maxScrambleDepth,
            totalSteps: rec.totalSteps,
            batchSize: rec.batchSize,
            evalInterval: rec.evalInterval,
            neural: isNN
              ? { ...s.config.neural, learningRate: rec.learningRate }
              : s.config.neural,
            search: {
              ...s.config.search,
              strategy: paradigm === 'adi' ? 'weighted-astar' : 'beam',
            },
            name: `My ${modelFamily} (${paradigm})`,
          },
        };
      }),

    setRewardPreset: (presetId) =>
      set((s) => ({
        config: {
          ...s.config,
          reward: { ...REWARD_PRESETS[presetId].config },
        },
      })),

    updateReward: (patch) =>
      set((s) => ({
        config: {
          ...s.config,
          reward: {
            ...s.config.reward,
            ...patch,
            presetId: 'custom',
          },
        },
      })),

    startTraining: async () => {
      ensureProgressSubscription();
      desiredControl = 'running';
      const { config, resumeSource } = get();
      const startDepth = config.curriculumAutoAdvance
        ? Math.min(config.maxScrambleDepth, Math.max(2, resumeSource?.meta.maxDepthTrained ?? 2))
        : config.maxScrambleDepth;

      set({
        activeTab: 'train',
        statusMessage: null,
        lastTrainedMeta: null,
        lastTrainedBlob: null,
        lastSavedId: null,
        progress: {
          ...EMPTY_PROGRESS,
          status: 'initializing',
          totalSteps: config.totalSteps,
          curriculumDepth: startDepth,
          evalByDepth: resumeSource?.meta.evalByDepth ? [...resumeSource.meta.evalByDepth] : [],
        },
      });

      try {
        const result = await mlWorkerClient.startTraining(config, resumeSource ?? undefined);
        const stoppedEarly = result.progress.status === 'stopped';
        set({
          progress: result.progress,
          lastTrainedMeta: result.meta,
          lastTrainedBlob: result.blob,
          statusMessage: stoppedEarly
            ? `Training stopped at step ${result.progress.currentStep}/${result.progress.totalSteps}. You can still save or test this checkpoint!`
            : `Training finished! Click "Save to Solver" to persist & use "${result.meta.name}".`,
        });
      } catch (err) {
        set((s) => ({
          progress: {
            ...s.progress,
            status: 'error',
            error: err instanceof Error ? err.message : String(err),
          },
        }));
      }
    },

    pauseTraining: async () => {
      desiredControl = 'paused';
      set((s) => ({
        progress:
          s.progress.status === 'training' || s.progress.status === 'initializing'
            ? { ...s.progress, status: 'paused' }
            : s.progress,
      }));
      await mlWorkerClient.pauseTraining();
    },

    resumeTraining: async () => {
      desiredControl = 'running';
      set((s) => ({
        progress:
          s.progress.status === 'paused'
            ? { ...s.progress, status: 'training' }
            : s.progress,
      }));
      await mlWorkerClient.resumeTraining();
    },

    stopTraining: async () => {
      desiredControl = 'stopped';
      set((s) => ({
        progress:
          s.progress.status === 'training' ||
          s.progress.status === 'initializing' ||
          s.progress.status === 'paused'
            ? { ...s.progress, status: 'stopped' }
            : s.progress,
      }));
      await mlWorkerClient.stopTraining();
    },

    saveTrainedModel: async (customName) => {
      const { lastTrainedMeta, lastTrainedBlob } = get();
      if (!lastTrainedMeta || !lastTrainedBlob) return null;

      const meta: ModelArtifactMeta = {
        ...lastTrainedMeta,
        name: customName?.trim() || lastTrainedMeta.name,
      };
      await saveUserModel(meta, lastTrainedBlob);
      registerUserMlModel(meta, lastTrainedBlob);
      await get().refreshModels();

      set({
        lastTrainedMeta: meta,
        lastSavedId: meta.id,
        statusMessage: `Saved "${meta.name}" to IndexedDB and added it to the Solver dropdown!`,
      });
      return meta;
    },

    refreshModels: async () => {
      const [userModels, pretrainedModels] = await Promise.all([
        listUserModelMetas(),
        fetchPretrainedManifest(),
      ]);
      set({ userModels, pretrainedModels });
    },

    removeUserModel: async (id) => {
      await deleteUserModel(id);
      unregisterUserMlModel(id);
      await get().refreshModels();
      set({ statusMessage: 'Model removed from IndexedDB & Solver dropdown.' });
    },

    exportModel: async (id) => {
      const { userModels } = get();
      const meta = userModels.find((m) => m.id === id);
      if (!meta) return;
      const blob = await loadUserModelBlob(id);
      if (!blob) return;

      const packed = packModelFile(meta, blob);
      const url = URL.createObjectURL(new Blob([packed], { type: 'application/octet-stream' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = `${meta.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.cubex-model.bin`;
      a.click();
      URL.revokeObjectURL(url);
    },

    importModel: async (file) => {
      try {
        const buffer = await file.arrayBuffer();
        const { meta, blob } = unpackModelFile(buffer);
        const imported: ModelArtifactMeta = {
          ...meta,
          id: `user-import-${Date.now()}`,
          source: 'user',
          createdAt: Date.now(),
        };
        await saveUserModel(imported, blob);
        registerUserMlModel(imported, blob);
        await get().refreshModels();
        set({ statusMessage: `Imported "${imported.name}" into your Solver dropdown!` });
      } catch (err) {
        set({
          statusMessage: `Import failed: ${err instanceof Error ? err.message : 'Invalid file'}`,
        });
      }
    },

    setStatusMessage: (statusMessage) => set({ statusMessage }),
  };
});
