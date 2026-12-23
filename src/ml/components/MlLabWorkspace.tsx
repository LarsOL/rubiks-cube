import {
  Activity,
  BrainCircuit,
  Database,
  Loader2,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Save,
  Shuffle,
  Sliders,
  Square,
  TestTube2,
  X,
} from 'lucide-react';
import React, { useState } from 'react';
import {
  applyMoves,
  createSolvedCube,
  cubeStateToFacelets,
  generateScramble,
  isCubeSolved,
} from '../../core/cubeEngine';
import { useCubeStore } from '../../store/useCubeStore';
import {
  ComputeBackend,
  FeatureEncoding,
  isNeuralFamily,
  ModelFamily,
  SearchStrategy,
  ThermalMode,
  TrainingParadigm,
  TrainingSizePreset,
} from '../types';
import { useMlStore } from '../useMlStore';
import { mlWorkerClient } from '../workers/mlWorkerClient';
import { ModelManager } from './ModelManager';
import { RewardConfigurator } from './RewardConfigurator';
import { TrainingCharts } from './TrainingCharts';
import { formatEta } from './lossChartUtils';

const PARADIGMS: { id: TrainingParadigm; label: string; sub: string }[] = [
  { id: 'efficientcube', label: 'EfficientCube', sub: 'Self-supervised policy (fastest!)' },
  { id: 'adi', label: 'DeepCubeA (ADI)', sub: 'Bellman value iteration' },
  { id: 'dqn', label: 'Double DQN (RL)', sub: 'Reward-driven Q-learning' },
  { id: 'imitation', label: 'Imitation (Teacher)', sub: 'Clone CFOP / Kociemba' },
];

const MODEL_FAMILIES: { id: ModelFamily; label: string; group: 'NN' | 'Tree / Linear' }[] = [
  { id: 'resnet-mlp', label: 'DeepCubeA ResNet-MLP', group: 'NN' },
  { id: 'mlp', label: 'Feedforward MLP', group: 'NN' },
  { id: 'cubie-attention', label: 'Cubie-Attention Transformer', group: 'NN' },
  { id: 'random-forest', label: 'Random Forest (TypedArray)', group: 'Tree / Linear' },
  { id: 'extra-trees', label: 'ExtraTrees (Fast Forest)', group: 'Tree / Linear' },
  { id: 'gbdt', label: 'GBDT (Boosted Trees)', group: 'Tree / Linear' },
  { id: 'linear', label: 'Linear / Softmax Baseline', group: 'Tree / Linear' },
];

export const MlLabWorkspace: React.FC = () => {
  const isOpen = useMlStore((s) => s.isOpen);
  const expanded = useMlStore((s) => s.expanded);
  const activeTab = useMlStore((s) => s.activeTab);
  const config = useMlStore((s) => s.config);
  const trainingSize = useMlStore((s) => s.trainingSize);
  const resumeSource = useMlStore((s) => s.resumeSource);
  const progress = useMlStore((s) => s.progress);
  const lastTrainedMeta = useMlStore((s) => s.lastTrainedMeta);
  const lastTrainedBlob = useMlStore((s) => s.lastTrainedBlob);
  const lastSavedId = useMlStore((s) => s.lastSavedId);
  const statusMessage = useMlStore((s) => s.statusMessage);

  const closeLab = useMlStore((s) => s.closeLab);
  const toggleExpanded = useMlStore((s) => s.toggleExpanded);
  const setActiveTab = useMlStore((s) => s.setActiveTab);
  const updateConfig = useMlStore((s) => s.updateConfig);
  const setTrainingSize = useMlStore((s) => s.setTrainingSize);
  const clearResumeSource = useMlStore((s) => s.clearResumeSource);
  const prepareContinueFromLastTrained = useMlStore((s) => s.prepareContinueFromLastTrained);
  const setParadigm = useMlStore((s) => s.setParadigm);
  const setModelFamily = useMlStore((s) => s.setModelFamily);
  const setRewardPreset = useMlStore((s) => s.setRewardPreset);
  const updateReward = useMlStore((s) => s.updateReward);
  const startTraining = useMlStore((s) => s.startTraining);
  const pauseTraining = useMlStore((s) => s.pauseTraining);
  const resumeTraining = useMlStore((s) => s.resumeTraining);
  const stopTraining = useMlStore((s) => s.stopTraining);
  const saveTrainedModel = useMlStore((s) => s.saveTrainedModel);
  const setStatusMessage = useMlStore((s) => s.setStatusMessage);

  const [testingCheckpoint, setTestingCheckpoint] = useState(false);
  const [testFeedback, setTestFeedback] = useState<{
    kind: 'success' | 'warn' | 'error';
    text: string;
    suggestDepthScramble?: boolean;
  } | null>(null);

  if (!isOpen) return null;

  const isRunning = progress.status === 'training' || progress.status === 'initializing';
  const isPaused = progress.status === 'paused';
  const isNN = isNeuralFamily(config.modelFamily);
  const trainedDepth = Math.max(1, progress.curriculumDepth || config.maxScrambleDepth || 3);
  const pctDone =
    progress.totalSteps > 0
      ? Math.min(100, Math.round((progress.currentStep / progress.totalSteps) * 100))
      : 0;

  const solveWithCheckpoint = async (facelets: Uint8Array) => {
    try {
      return await mlWorkerClient.solveWithActiveCheckpoint(facelets, config.search);
    } catch {
      if (lastTrainedMeta && lastTrainedBlob) {
        return mlWorkerClient.solveWithSavedModel(
          lastTrainedMeta,
          lastTrainedBlob,
          facelets,
          config.search
        );
      }
      throw new Error('No trained model checkpoint available yet.');
    }
  };

  const handleTestOn3DCube = async (mode: 'current' | 'depth-scramble' = 'current') => {
    setTestingCheckpoint(true);
    setTestFeedback(null);
    setStatusMessage(null);
    try {
      let cubeStore = useCubeStore.getState();
      const shouldScramble = mode === 'depth-scramble' || cubeStore.isSolved;
      let scrambleLabel = '';

      if (shouldScramble) {
        const depth = Math.max(2, trainedDepth);
        // Generate QTM-friendly scramble matching the model's action space
        const moves = generateScramble(depth).map((m) =>
          config.actionSpace === 12 && m.endsWith('2') ? (m[0] as typeof m) : m
        );
        const scrambledCube = applyMoves(createSolvedCube(), moves);
        useCubeStore.setState({
          cubeState: scrambledCube,
          isSolved: isCubeSolved(scrambledCube),
          activeMove: null,
          moveQueue: [],
          history: [],
          redoStack: [],
          moveCount: 0,
          solution: null,
          solutionStartCube: null,
          solutionStartHistory: [],
          solutionStartMoveCount: 0,
          solutionMoveCursor: 0,
          hint: null,
          isAutoPlaying: false,
          solverError: null,
        });
        scrambleLabel = ` (${moves.join(' ')})`;
        cubeStore = useCubeStore.getState();
      }

      const facelets = cubeStateToFacelets(cubeStore.cubeState);
      const res = await solveWithCheckpoint(facelets);
      if (res.solved) {
        useCubeStore
          .getState()
          .runAlgorithm(
            res.moves,
            'step-guide',
            `ML Checkpoint (${res.moves.length} moves)`
          );
        // Immediately animate the solution live on the 3D cube!
        useCubeStore.getState().toggleAutoPlay();
        const msg = `Solved${scrambleLabel} in ${res.moves.length} moves (${res.moves.join(' ')} · ${res.nodesExpanded} nodes in ${res.elapsedMs}ms) — animating on 3D cube!`;
        setTestFeedback({ kind: 'success', text: msg });
      } else {
        const msg = `Could not solve this cube within ${res.nodesExpanded} nodes (${res.elapsedMs}ms). This model was trained up to depth d ≤ ${trainedDepth}.`;
        setTestFeedback({ kind: 'warn', text: msg, suggestDepthScramble: true });
      }
    } catch (err) {
      setTestFeedback({
        kind: 'error',
        text: err instanceof Error ? err.message : 'Checkpoint test failed.',
      });
    } finally {
      setTestingCheckpoint(false);
    }
  };

  return (
    <section
      aria-label="Cubex ML Lab"
      className={`fixed left-5 top-22 bottom-16 z-30 flex flex-col overflow-hidden rounded-2xl border border-indigo-400/25 bg-zinc-950/92 backdrop-blur-2xl shadow-2xl shadow-black/75 transition-[width] duration-200 ${
        expanded ? 'w-[min(860px,calc(100vw-2.5rem))]' : 'w-[min(530px,calc(100vw-2.5rem))]'
      }`}
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-500 to-indigo-600 shadow-md shadow-indigo-500/25">
            <BrainCircuit className="h-4 w-4 text-white" />
          </div>
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-white">
              ML & RL Training Lab
            </h2>
            <p className="text-[10px] text-zinc-400">
              Train Neural Networks or Classical Trees in a Web Worker · Plugs straight into Solver
            </p>
          </div>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={toggleExpanded}
            className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
            title={expanded ? 'Compact split view' : 'Expand ML Lab'}
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={closeLab}
            className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
            title="Close ML Lab"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Navigation Tabs */}
      <div className="grid grid-cols-3 gap-1 border-b border-white/10 bg-white/[0.02] p-2">
        {[
          { id: 'setup' as const, label: '1. Configure', icon: Sliders },
          { id: 'train' as const, label: '2. Train & Stats', icon: Activity },
          { id: 'models' as const, label: '3. Models', icon: Database },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex items-center justify-center gap-1.5 rounded-xl py-2 text-xs font-semibold transition cursor-pointer ${
                active
                  ? 'bg-indigo-500/25 text-white ring-1 ring-indigo-400/45'
                  : 'text-zinc-400 hover:bg-white/[0.05] hover:text-zinc-200'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Status Banner */}
      {statusMessage && (
        <div className="flex items-center justify-between gap-2 border-b border-indigo-400/20 bg-indigo-500/12 px-4 py-2 text-[11px] text-indigo-100">
          <span>{statusMessage}</span>
          <button
            type="button"
            onClick={() => setStatusMessage(null)}
            className="text-indigo-300 hover:text-white cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {activeTab === 'setup' && (
          <>
            {resumeSource && (
              <div className="flex items-start justify-between gap-2.5 rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-3 py-2.5">
                <div className="min-w-0">
                  <div className="text-[11px] font-semibold text-emerald-200">
                    Continuing from: {resumeSource.meta.name}
                  </div>
                  <p className="mt-0.5 text-[10px] text-emerald-100/75">
                    Starts at d≤{resumeSource.meta.maxDepthTrained} ·{' '}
                    {resumeSource.meta.paramCount.toLocaleString()} params ·{' '}
                    {resumeSource.meta.modelFamily}. Architecture &amp; encoding are locked to match
                    saved weights; steps, depth, batch size, LR &amp; search are editable.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={clearResumeSource}
                  className="shrink-0 rounded-lg border border-white/15 bg-white/8 px-2 py-1 text-[10px] font-semibold text-zinc-200 hover:bg-white/15 cursor-pointer"
                  title="Discard loaded checkpoint and train from scratch"
                >
                  From Scratch
                </button>
              </div>
            )}

            {/* Model Name */}
            <div className="space-y-1">
              <label className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                Run / Model Name
              </label>
              <input
                type="text"
                value={config.name}
                onChange={(e) => updateConfig({ name: e.target.value })}
                className="w-full rounded-xl border border-white/12 bg-zinc-900/90 px-3 py-2 text-xs text-white outline-none focus:border-indigo-400/60"
              />
            </div>

            {/* Training Algorithm / Paradigm */}
            <div className="space-y-1.5">
              <label className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                Training Paradigm
              </label>
              <div className="grid grid-cols-2 gap-1.5">
                {PARADIGMS.map((p) => {
                  const active = config.paradigm === p.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setParadigm(p.id)}
                      className={`rounded-xl border px-3 py-2 text-left transition cursor-pointer ${
                        active
                          ? 'border-indigo-400/50 bg-indigo-500/20 text-white'
                          : 'border-white/8 bg-white/[0.03] text-zinc-300 hover:bg-white/[0.07]'
                      }`}
                    >
                      <div className="text-xs font-semibold">{p.label}</div>
                      <div className="text-[10px] text-zinc-400">{p.sub}</div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Model Family & Encoding */}
            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1">
                <label className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                  Model Architecture
                </label>
                <select
                  value={config.modelFamily}
                  disabled={Boolean(resumeSource)}
                  onChange={(e) => setModelFamily(e.target.value as ModelFamily)}
                  className="w-full rounded-xl border border-white/12 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 outline-none focus:border-indigo-400/60 disabled:opacity-50"
                >
                  <optgroup label="Neural Networks (TF.js)">
                    {MODEL_FAMILIES.filter((f) => f.group === 'NN').map((f) => (
                      <option key={f.id} value={f.id}>
                        {f.label}
                      </option>
                    ))}
                  </optgroup>
                  <optgroup label="Classical ML (TypedArray)">
                    {MODEL_FAMILIES.filter((f) => f.group !== 'NN').map((f) => (
                      <option key={f.id} value={f.id}>
                        {f.label}
                      </option>
                    ))}
                  </optgroup>
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                  State Feature Encoding
                </label>
                <select
                  value={config.encoding}
                  disabled={Boolean(resumeSource)}
                  onChange={(e) => updateConfig({ encoding: e.target.value as FeatureEncoding })}
                  className="w-full rounded-xl border border-white/12 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 outline-none focus:border-indigo-400/60 disabled:opacity-50"
                >
                  <option value="facelet-onehot">Facelet One-Hot (288d — Best for NNs)</option>
                  <option value="cubie-engineered">Cubie & Stage Features (60d — Best for Trees)</option>
                  <option value="hybrid">Hybrid Combined (348d)</option>
                </select>
              </div>
            </div>

            {/* Architecture-Specific Hyperparameters */}
            <div className="rounded-xl border border-white/10 bg-white/[0.025] p-3 space-y-2.5">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                {isNN ? 'Neural Network Hyperparameters' : 'Tree / Linear Hyperparameters'}
              </span>

              {isNN ? (
                <div className="grid grid-cols-3 gap-2.5">
                  <label className="space-y-1">
                    <span className="text-[10px] text-zinc-400">
                      {config.modelFamily === 'cubie-attention' ? 'Token Dim' : 'Layer Width'}
                    </span>
                    <select
                      value={
                        config.modelFamily === 'cubie-attention'
                          ? config.neural.attentionDim
                          : config.neural.hiddenUnits[0]
                      }
                      disabled={Boolean(resumeSource)}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        updateConfig({
                          neural:
                            config.modelFamily === 'cubie-attention'
                              ? { ...config.neural, attentionDim: v }
                              : { ...config.neural, hiddenUnits: [v, v] },
                        });
                      }}
                      className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 disabled:opacity-50"
                    >
                      {(config.modelFamily === 'cubie-attention'
                        ? [16, 32, 48, 64]
                        : Array.from(new Set([64, 128, 256, 512, config.neural.hiddenUnits[0]])).sort(
                            (a, b) => a - b
                          )
                      ).map((w) => (
                        <option key={w} value={w}>
                          {w}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1">
                    <span className="text-[10px] text-zinc-400">
                      {config.modelFamily === 'resnet-mlp' ? 'Res Blocks' : 'Activation'}
                    </span>
                    {config.modelFamily === 'resnet-mlp' ? (
                      <select
                        value={config.neural.residualBlocks}
                        disabled={Boolean(resumeSource)}
                        onChange={(e) =>
                          updateConfig({
                            neural: { ...config.neural, residualBlocks: Number(e.target.value) },
                          })
                        }
                        className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 disabled:opacity-50"
                      >
                        {[1, 2, 3, 4, 5, 6].map((b) => (
                          <option key={b} value={b}>
                            {b} blocks
                          </option>
                        ))}
                      </select>
                    ) : (
                      <select
                        value={config.neural.activation}
                        disabled={Boolean(resumeSource)}
                        onChange={(e) =>
                          updateConfig({
                            neural: {
                              ...config.neural,
                              activation: e.target.value as 'relu' | 'gelu' | 'elu',
                            },
                          })
                        }
                        className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 disabled:opacity-50"
                      >
                        <option value="relu">ReLU</option>
                        <option value="gelu">GELU-like</option>
                        <option value="elu">ELU</option>
                      </select>
                    )}
                  </label>

                  <label className="space-y-1">
                    <span className="text-[10px] text-zinc-400">Learning Rate (Cosine Start)</span>
                    <select
                      value={config.neural.learningRate}
                      onChange={(e) =>
                        updateConfig({
                          neural: { ...config.neural, learningRate: Number(e.target.value) },
                        })
                      }
                      className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 font-mono text-xs text-zinc-100"
                    >
                      {Array.from(
                        new Set([
                          0.0001,
                          0.0003,
                          0.0005,
                          0.0008,
                          0.001,
                          0.0015,
                          0.002,
                          0.0025,
                          0.003,
                          0.005,
                          0.01,
                          config.neural.learningRate,
                        ])
                      )
                        .sort((a, b) => a - b)
                        .map((lr) => (
                          <option key={lr} value={lr}>
                            {lr}
                          </option>
                        ))}
                    </select>
                  </label>
                </div>
              ) : (
                <div className="grid grid-cols-3 gap-2.5">
                  <label className="space-y-1">
                    <span className="text-[10px] text-zinc-400">Trees / Rounds</span>
                    <input
                      type="number"
                      min={4}
                      max={150}
                      value={config.tree.numTrees}
                      onChange={(e) => {
                        const n = Math.max(4, Math.min(150, Number(e.target.value) || 16));
                        updateConfig({
                          tree: { ...config.tree, numTrees: n },
                          totalSteps: config.modelFamily === 'linear' ? config.totalSteps : n,
                        });
                      }}
                      className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 font-mono text-xs text-zinc-100"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[10px] text-zinc-400">Max Tree Depth</span>
                    <input
                      type="number"
                      min={3}
                      max={14}
                      value={config.tree.maxDepth}
                      onChange={(e) =>
                        updateConfig({
                          tree: { ...config.tree, maxDepth: Number(e.target.value) || 8 },
                        })
                      }
                      className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 font-mono text-xs text-zinc-100"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[10px] text-zinc-400">Learning Rate</span>
                    <input
                      type="number"
                      step={0.02}
                      min={0.02}
                      max={0.5}
                      value={config.tree.learningRate}
                      onChange={(e) =>
                        updateConfig({
                          tree: { ...config.tree, learningRate: Number(e.target.value) || 0.12 },
                        })
                      }
                      className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 font-mono text-xs text-zinc-100"
                    />
                  </label>
                </div>
              )}
            </div>

            {/* Training Size Preset + Budget, Curriculum, Search & Hardware */}
            <div className="flex items-center justify-between gap-3 rounded-xl border border-indigo-400/20 bg-indigo-500/[0.06] px-3 py-2">
              <div className="min-w-0">
                <div className="text-[11px] font-semibold text-indigo-100">Training Size Preset</div>
                <p className="text-[10px] text-zinc-400">
                  Sets depth, steps, batch size, net width, LR &amp; beam width together.
                </p>
              </div>
              <select
                aria-label="Training Size Preset"
                value={trainingSize}
                onChange={(e) => setTrainingSize(e.target.value as TrainingSizePreset)}
                className="shrink-0 rounded-lg border border-indigo-400/30 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-indigo-100"
              >
                <option value="small">Small (Depth 5–7 · 1k)</option>
                <option value="medium">Medium (Depth 7–10 · 5k)</option>
                <option value="large">Large (Depth 10–20 · 200k)</option>
              </select>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <label className="space-y-1">
                <span className="text-[10px] text-zinc-400">Max Scramble Depth</span>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={config.maxScrambleDepth}
                  onChange={(e) =>
                    updateConfig({
                      maxScrambleDepth: Math.max(1, Math.min(20, Number(e.target.value) || 10)),
                    })
                  }
                  className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </label>

              <label className="space-y-1">
                <span className="text-[10px] text-zinc-400">Training Steps</span>
                <input
                  type="number"
                  min={10}
                  max={200000}
                  value={config.totalSteps}
                  onChange={(e) =>
                    updateConfig({
                      totalSteps: Math.max(10, Math.min(200000, Number(e.target.value) || 5000)),
                    })
                  }
                  className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </label>

              <label className="space-y-1">
                <span className="text-[10px] text-zinc-400">Batch Size</span>
                <input
                  type="number"
                  min={16}
                  max={4096}
                  value={config.batchSize}
                  onChange={(e) =>
                    updateConfig({
                      batchSize: Math.max(16, Math.min(4096, Number(e.target.value) || 512)),
                    })
                  }
                  className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </label>
            </div>

            {/* Auto-Curriculum Learning Toggle & Advance Threshold */}
            <div className="flex items-center justify-between gap-3 rounded-xl border border-white/10 bg-white/[0.025] px-3 py-2">
              <div className="min-w-0">
                <div className="text-[11px] font-semibold text-zinc-200">
                  Auto-Curriculum Learning
                </div>
                <p className="text-[10px] text-zinc-400">
                  {config.curriculumAutoAdvance
                    ? `Starts at d=2 and advances +1 up to d=${config.maxScrambleDepth} when solve rate ≥ ${Math.round(config.curriculumThreshold * 100)}%.`
                    : `Off — trains across all depths 1..${config.maxScrambleDepth} right from step 1.`}
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-2">
                {config.curriculumAutoAdvance && (
                  <select
                    aria-label="Curriculum advance threshold"
                    value={config.curriculumThreshold}
                    onChange={(e) =>
                      updateConfig({ curriculumThreshold: Number(e.target.value) })
                    }
                    className="rounded-lg border border-white/12 bg-zinc-900 px-2 py-1 font-mono text-[10px] text-zinc-200"
                    title="Solve rate needed at current depth to unlock next depth"
                  >
                    {[0.5, 0.65, 0.75, 0.8, 0.9].map((t) => (
                      <option key={t} value={t}>
                        ≥ {Math.round(t * 100)}%
                      </option>
                    ))}
                  </select>
                )}
                <button
                  type="button"
                  role="switch"
                  aria-checked={config.curriculumAutoAdvance}
                  aria-label="Auto-Curriculum Learning"
                  onClick={() =>
                    updateConfig({ curriculumAutoAdvance: !config.curriculumAutoAdvance })
                  }
                  className={`flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 transition cursor-pointer ${
                    config.curriculumAutoAdvance
                      ? 'bg-indigo-500 justify-end'
                      : 'bg-white/15 justify-start'
                  }`}
                >
                  <span className="h-4 w-4 rounded-full bg-white shadow" />
                </button>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <label className="space-y-1">
                <span className="text-[10px] text-zinc-400">Solve Search Mode</span>
                <select
                  value={config.search.strategy}
                  onChange={(e) =>
                    updateConfig({
                      search: { ...config.search, strategy: e.target.value as SearchStrategy },
                    })
                  }
                  className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100"
                >
                  <option value="beam">Beam Search</option>
                  <option value="weighted-astar">Weighted A*</option>
                  <option value="greedy">Greedy (No Search)</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-[10px] text-zinc-400">Compute Backend</span>
                <select
                  value={config.backend}
                  onChange={(e) => updateConfig({ backend: e.target.value as ComputeBackend })}
                  className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100"
                >
                  <option value="auto">Auto (WebGPU→WASM)</option>
                  <option value="webgpu">WebGPU</option>
                  <option value="webgl">WebGL</option>
                  <option value="wasm">WASM (SIMD)</option>
                  <option value="cpu">CPU</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-[10px] text-zinc-400">Laptop Thermal Mode</span>
                <select
                  value={config.thermalMode}
                  onChange={(e) => updateConfig({ thermalMode: e.target.value as ThermalMode })}
                  className="w-full rounded-lg border border-white/12 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100"
                >
                  <option value="eco">Eco (Coolest)</option>
                  <option value="balanced">Balanced</option>
                  <option value="turbo">Turbo (Max Speed)</option>
                </select>
              </label>
            </div>

            {/* Reward Function Designer */}
            <RewardConfigurator
              reward={config.reward}
              onSelectPreset={setRewardPreset}
              onChange={updateReward}
            />

            <button
              type="button"
              onClick={() => void startTraining()}
              disabled={isRunning}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-cyan-500 py-3 text-xs font-semibold text-white shadow-lg shadow-indigo-500/25 transition hover:from-indigo-400 hover:to-cyan-400 disabled:opacity-40 cursor-pointer"
            >
              <Play className="h-4 w-4" />
              {resumeSource ? 'Continue Training from Checkpoint' : 'Start Training in Web Worker'}
            </button>
          </>
        )}

        {activeTab === 'train' && (
          <>
            {/* Live Controls & Progress Bar */}
            <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      isRunning
                        ? 'bg-emerald-400 animate-pulse'
                        : isPaused
                          ? 'bg-amber-400'
                          : progress.status === 'stopped'
                            ? 'bg-rose-400'
                            : progress.status === 'error'
                              ? 'bg-red-400'
                              : 'bg-indigo-400'
                    }`}
                  />
                  <span className="text-xs font-semibold capitalize text-white">
                    {progress.status}
                  </span>
                  <div className="group relative inline-flex">
                    <span
                      className={`rounded bg-white/8 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200 ${
                        progress.backendBenchmarks && progress.backendBenchmarks.length > 0
                          ? 'cursor-help border border-cyan-400/25'
                          : ''
                      }`}
                    >
                      {progress.activeBackend}
                    </span>
                    {progress.backendBenchmarks && progress.backendBenchmarks.length > 0 && (
                      <div className="pointer-events-none absolute left-0 top-full z-30 mt-1.5 hidden w-72 rounded-lg border border-white/15 bg-zinc-950/95 p-2.5 shadow-xl backdrop-blur-md group-hover:block">
                        <div className="mb-1.5 text-[9px] font-semibold uppercase tracking-wider text-zinc-400">
                          Backend Benchmark
                        </div>
                        <div className="space-y-1 font-mono text-[10px]">
                          {progress.backendBenchmarks.map((b, idx) => (
                            <div
                              key={b.backend}
                              className={`flex items-center justify-between gap-3 ${
                                b.error
                                  ? 'text-zinc-500'
                                  : idx === 0
                                    ? 'font-semibold text-emerald-300'
                                    : 'text-zinc-300'
                              }`}
                            >
                              <span className="shrink-0">
                                {!b.error && idx === 0 ? '★ ' : '  '}
                                {b.label}
                              </span>
                              {b.error ? (
                                <span className="truncate text-right text-[9px] text-zinc-500">
                                  {b.error}
                                </span>
                              ) : (
                                <span className="shrink-0 tabular-nums">
                                  {b.stepsPerSec}/s{' '}
                                  <span className="text-zinc-500">({Math.round(b.msPerStep)}ms)</span>
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
                <span className="font-mono text-[11px] text-zinc-300">
                  Step {progress.currentStep} / {progress.totalSteps} ({pctDone}%)
                </span>
              </div>

              <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-indigo-500 via-cyan-400 to-emerald-400 transition-all duration-200"
                  style={{ width: `${pctDone}%` }}
                />
              </div>

              <div className="grid grid-cols-5 gap-2 text-center">
                {[
                  ['Curriculum', `d ≤ ${progress.curriculumDepth}`],
                  ['Throughput', `${progress.stepsPerSec}/s`],
                  [
                    'ETA',
                    isRunning || isPaused
                      ? formatEta(
                          Math.max(0, progress.totalSteps - progress.currentStep),
                          progress.stepsPerSec
                        )
                      : 'Done',
                  ],
                  [
                    progress.currentLr !== undefined ? 'LR (Cos)' : 'Params',
                    progress.currentLr !== undefined
                      ? progress.currentLr.toExponential(1)
                      : progress.paramCount.toLocaleString(),
                  ],
                  ['Elapsed', `${(progress.elapsedMs / 1000).toFixed(1)}s`],
                ].map(([label, val]) => (
                  <div key={label} className="rounded-lg bg-zinc-950/70 px-1.5 py-1.5">
                    <div className="text-[9px] uppercase tracking-wider text-zinc-500">{label}</div>
                    <div className="font-mono text-[11px] font-semibold text-zinc-100">{val}</div>
                  </div>
                ))}
              </div>

              {progress.error && (
                <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
                  {progress.error}
                </div>
              )}

              {/* Action buttons */}
              <div className="flex flex-wrap items-center gap-2">
                {!isRunning && !isPaused ? (
                  <button
                    type="button"
                    onClick={() => void startTraining()}
                    className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-indigo-500 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-400 cursor-pointer"
                  >
                    <Play className="h-3.5 w-3.5" />
                    {progress.currentStep > 0 ? 'Train Again' : 'Start Training'}
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => void (isPaused ? resumeTraining() : pauseTraining())}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-amber-500/90 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 cursor-pointer"
                    >
                      {isPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                      {isPaused ? 'Resume' : 'Pause'}
                    </button>
                    <button
                      type="button"
                      onClick={() => void stopTraining()}
                      className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-red-400/30 bg-red-500/15 px-3 py-2 text-xs font-semibold text-red-200 hover:bg-red-500/25 cursor-pointer"
                    >
                      <Square className="h-3.5 w-3.5" />
                      Stop
                    </button>
                  </>
                )}

                {lastTrainedMeta && (
                  <>
                    <button
                      type="button"
                      onClick={prepareContinueFromLastTrained}
                      className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-cyan-400/30 bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 cursor-pointer"
                      title="Keep these trained weights and configure more steps or deeper scrambles"
                    >
                      <Play className="h-3.5 w-3.5" />
                      Continue
                    </button>
                    <button
                      type="button"
                      onClick={() => void saveTrainedModel()}
                      disabled={lastSavedId === lastTrainedMeta.id}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-emerald-500/90 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-400 disabled:opacity-50 cursor-pointer"
                    >
                      <Save className="h-3.5 w-3.5" />
                      {lastSavedId === lastTrainedMeta.id ? 'Saved in Solver!' : 'Save to Solver'}
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleTestOn3DCube('current')}
                      disabled={testingCheckpoint}
                      className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/15 bg-white/8 px-3 py-2 text-xs font-semibold text-white hover:bg-white/15 disabled:opacity-40 cursor-pointer"
                      title="Solve the live 3D cube and watch the animation (auto-scrambles to trained depth if already solved)"
                    >
                      {testingCheckpoint ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-300" />
                      ) : (
                        <TestTube2 className="h-3.5 w-3.5 text-cyan-300" />
                      )}
                      {testingCheckpoint ? 'Testing…' : 'Test 3D'}
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleTestOn3DCube('depth-scramble')}
                      disabled={testingCheckpoint}
                      className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-cyan-400/30 bg-cyan-500/12 px-2.5 py-2 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-40 cursor-pointer"
                      title={`Apply a fresh depth-${trainedDepth} scramble to the 3D cube and watch this checkpoint solve it`}
                    >
                      <Shuffle className="h-3.5 w-3.5" />
                      Demo d≤{trainedDepth}
                    </button>
                  </>
                )}
              </div>

              {testFeedback && (
                <div
                  className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-[11px] ${
                    testFeedback.kind === 'success'
                      ? 'border-emerald-400/30 bg-emerald-500/12 text-emerald-200'
                      : testFeedback.kind === 'warn'
                        ? 'border-amber-400/30 bg-amber-500/12 text-amber-200'
                        : 'border-red-400/30 bg-red-500/12 text-red-200'
                  }`}
                >
                  <span className="leading-snug">{testFeedback.text}</span>
                  {testFeedback.suggestDepthScramble && (
                    <button
                      type="button"
                      onClick={() => void handleTestOn3DCube('depth-scramble')}
                      disabled={testingCheckpoint}
                      className="shrink-0 rounded-lg bg-amber-400/20 px-2 py-1 text-[10px] font-semibold text-amber-100 hover:bg-amber-400/30 cursor-pointer"
                    >
                      Try d≤{trainedDepth}
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* Live Diagnostics & Charts */}
            <TrainingCharts
              history={progress.history}
              evalByDepth={progress.evalByDepth}
              calibration={progress.calibration}
              featureImportances={progress.featureImportances}
            />
          </>
        )}

        {activeTab === 'models' && <ModelManager />}
      </div>
    </section>
  );
};

export default MlLabWorkspace;
