import { cubeStateToFacelets, isCubeSolved } from '../core/cubeEngine';
import { CubeState, MoveNotation } from '../core/types';
import { solverRegistry } from '../solvers/registry';
import { SolverPlugin, SolverResult, SolverStep } from '../solvers/types';
import { listUserModelMetas, loadUserModelBlob } from './storage/modelStore';
import { fetchPretrainedManifest, loadPretrainedModel } from './storage/pretrainedLoader';
import {
  DEFAULT_SEARCH_CONFIG,
  isNeuralFamily,
  ModelArtifactMeta,
  PretrainedManifestEntry,
  SearchConfig,
  SearchResult,
} from './types';
import { mlWorkerClient } from './workers/mlWorkerClient';

function buildMlSteps(
  moves: MoveNotation[],
  solverLabel: string,
  searchRes: SearchResult
): SolverStep[] {
  if (moves.length === 0) return [];
  const steps: SolverStep[] = [];
  const chunkSize = 4;
  let stepNum = 1;

  for (let i = 0; i < moves.length; i += chunkSize) {
    const chunk = moves.slice(i, i + chunkSize);
    steps.push({
      id: `ml-step-${stepNum}`,
      stage: solverLabel,
      title: `ML-Guided Move Group ${stepNum}`,
      explanation: `Found via ${solverLabel} (${searchRes.nodesExpanded} search nodes expanded in ${searchRes.elapsedMs}ms).`,
      moves: chunk,
      algorithmName: chunk.join(' '),
    });
    stepNum++;
  }
  return steps;
}

async function solveWithLoadedModel(
  meta: ModelArtifactMeta,
  blob: ArrayBuffer,
  state: CubeState,
  searchOverride?: SearchConfig
): Promise<SearchResult> {
  const facelets = cubeStateToFacelets(state);
  const search = searchOverride ?? meta.defaultSearch ?? DEFAULT_SEARCH_CONFIG;

  // Use dedicated Web Worker in browser; run directly via lazy imports in Node/Vitest
  if (typeof Worker !== 'undefined') {
    return mlWorkerClient.solveWithSavedModel(meta, blob, facelets, search);
  }

  const { searchSolution } = await import('./search');
  const model = isNeuralFamily(meta.modelFamily)
    ? (await (await import('./models/neuralModel')).deserializeNeuralModel(meta, blob, 'cpu')).model
    : (await import('./models/classicalModels')).deserializeClassicalModel(meta, blob);

  try {
    return await searchSolution(facelets, model, search);
  } finally {
    model.dispose();
  }
}

export function createUserMlSolverPlugin(
  meta: ModelArtifactMeta,
  blobProvider: () => Promise<ArrayBuffer | null>
): SolverPlugin {
  const badge = `${meta.modelFamily} · d≤${meta.maxDepthTrained}`;
  return {
    id: meta.id,
    name: meta.name,
    category: meta.source === 'pretrained' ? 'pretrained-ml' : 'user-ml',
    badge,
    description: meta.description,
    async solve(state: CubeState): Promise<SolverResult> {
      const start = performance.now();
      if (isCubeSolved(state)) {
        return {
          solverId: meta.id,
          solverName: meta.name,
          steps: [],
          allMoves: [],
          computeTimeMs: 0,
          summary: 'Cube is already solved!',
        };
      }

      const blob = await blobProvider();
      if (!blob) {
        throw new Error(`Stored weights for "${meta.name}" could not be found.`);
      }

      const res = await solveWithLoadedModel(meta, blob, state);
      if (!res.solved) {
        throw new Error(
          `${meta.name} could not solve this scramble within its search budget (${res.nodesExpanded} nodes). Try a shorter scramble or train deeper in ML Lab!`
        );
      }

      return {
        solverId: meta.id,
        solverName: meta.name,
        steps: buildMlSteps(res.moves, `${meta.modelFamily} (${meta.paradigm})`, res),
        allMoves: res.moves,
        computeTimeMs: Math.round(performance.now() - start),
        summary: `Solved in ${res.moves.length} moves (${res.nodesExpanded} nodes).`,
      };
    },
  };
}

export function createPretrainedSolverPlugin(entry: PretrainedManifestEntry): SolverPlugin {
  return {
    id: entry.id,
    name: entry.name,
    category: 'pretrained-ml',
    badge: entry.badge,
    description: entry.description,
    async solve(state: CubeState): Promise<SolverResult> {
      const start = performance.now();
      if (isCubeSolved(state)) {
        return {
          solverId: entry.id,
          solverName: entry.name,
          steps: [],
          allMoves: [],
          computeTimeMs: 0,
          summary: 'Cube is already solved!',
        };
      }

      const { meta, blob } = await loadPretrainedModel(entry);
      const res = await solveWithLoadedModel(meta, blob, state);
      if (!res.solved) {
        throw new Error(
          `${entry.name} reached its search budget (${res.nodesExpanded} nodes) without reaching solved. Try a shorter scramble (or Stage Drill) to test this pretrained model!`
        );
      }

      return {
        solverId: entry.id,
        solverName: entry.name,
        steps: buildMlSteps(res.moves, entry.name, res),
        allMoves: res.moves,
        computeTimeMs: Math.round(performance.now() - start),
        summary: `Solved in ${res.moves.length} moves (${res.nodesExpanded} nodes).`,
      };
    },
  };
}

let bootstrapped = false;

/**
 * Lightweight startup hook: reads tiny `public/models/manifest.json` (~1 KB)
 * and IndexedDB metadata records (no weight blobs or TF.js loaded until selected!).
 */
export async function bootstrapMlSolvers(): Promise<void> {
  if (bootstrapped) return;
  bootstrapped = true;

  const [pretrained, userMetas] = await Promise.all([
    fetchPretrainedManifest(),
    listUserModelMetas(),
  ]);

  for (const entry of pretrained) {
    solverRegistry.register(createPretrainedSolverPlugin(entry));
  }
  for (const meta of userMetas) {
    solverRegistry.register(
      createUserMlSolverPlugin(meta, () => loadUserModelBlob(meta.id))
    );
  }
}

export function registerUserMlModel(meta: ModelArtifactMeta, cachedBlob?: ArrayBuffer): void {
  solverRegistry.register(
    createUserMlSolverPlugin(meta, async () => cachedBlob ?? loadUserModelBlob(meta.id))
  );
}

export function unregisterUserMlModel(id: string): void {
  solverRegistry.unregister(id);
}
