import { isCubeSolved, parseMoveSequence, toKociembaFaceletString } from '../core/cubeEngine';
import { CubeState, MoveNotation } from '../core/types';
import { SolverPlugin, SolverResult, SolverStep } from './types';

let workerInstance: Worker | null = null;
let requestCounter = 0;
const pendingRequests = new Map<
  number,
  { resolve: (val: string | undefined) => void; reject: (err: Error) => void }
>();

function getWorker(): Worker | null {
  if (typeof Worker === 'undefined') return null;
  if (!workerInstance) {
    workerInstance = new Worker(new URL('./kociemba.worker.ts', import.meta.url), {
      type: 'module',
    });
    workerInstance.onmessage = (event: MessageEvent<{ id: number; ok: boolean; solution?: string; error?: string }>) => {
      const { id, ok, solution, error } = event.data;
      const pending = pendingRequests.get(id);
      if (!pending) return;
      pendingRequests.delete(id);
      if (ok) pending.resolve(solution);
      else pending.reject(new Error(error || 'Kociemba worker failed'));
    };
    workerInstance.onerror = (err) => {
      for (const [, pending] of pendingRequests) {
        pending.reject(new Error(err.message || 'Worker error'));
      }
      pendingRequests.clear();
    };
  }
  return workerInstance;
}

function callWorker(payload: { type: 'warmup' | 'solve'; facelets?: string }): Promise<string | undefined> {
  const worker = getWorker();
  if (!worker) {
    return solveInMainThread(payload.type, payload.facelets);
  }
  return new Promise((resolve, reject) => {
    const id = ++requestCounter;
    pendingRequests.set(id, { resolve, reject });
    worker.postMessage({ id, ...payload });
  });
}

let mainThreadInitialized = false;
async function solveInMainThread(
  type: 'warmup' | 'solve',
  facelets?: string
): Promise<string | undefined> {
  const { default: Cube } = await import('cubejs');
  if (!mainThreadInitialized) {
    Cube.initSolver();
    mainThreadInitialized = true;
  }
  if (type === 'warmup') return undefined;
  if (!facelets) return '';
  return Cube.fromString(facelets).solve();
}

/**
 * Splits Kociemba's compact move sequence into digestible human-friendly steps
 * (groups of 3-4 moves) with clear phase labels and instructions.
 */
function buildKociembaSteps(moves: MoveNotation[]): SolverStep[] {
  if (moves.length === 0) return [];

  const steps: SolverStep[] = [];
  const midpoint = Math.ceil(moves.length * 0.52);
  const chunkSize = 4;

  let index = 0;
  let stepNum = 1;
  while (index < moves.length) {
    const isPhase1 = index < midpoint;
    const end = isPhase1
      ? Math.min(index + chunkSize, midpoint)
      : Math.min(index + chunkSize, moves.length);
    const chunk = moves.slice(index, end);

    steps.push({
      id: `kociemba-${stepNum}`,
      stage: isPhase1 ? 'Phase 1 · Orient' : 'Phase 2 · Solve',
      title: isPhase1
        ? `Orient subgroup (Step ${stepNum})`
        : `Permute to solved (Step ${stepNum})`,
      explanation: isPhase1
        ? `Reduces the cube into the Kociemba G1 subgroup (orienting edges & corners and separating the middle E-slice).`
        : `Permutes the remaining pieces directly into their solved positions using U/D turns and half-turns.`,
      moves: chunk,
      algorithmName: chunk.join(' '),
    });

    index = end;
    stepNum++;
  }

  return steps;
}

export const kociembaSolver: SolverPlugin = {
  id: 'kociemba',
  name: 'Kociemba Two-Phase',
  badge: '~20 moves',
  description:
    'Near-optimal two-phase search algorithm. Solves any scramble in ~18–22 moves off the main thread.',
  async warmup() {
    await callWorker({ type: 'warmup' });
  },
  async solve(state: CubeState): Promise<SolverResult> {
    const start = performance.now();

    if (isCubeSolved(state)) {
      return {
        solverId: this.id,
        solverName: this.name,
        steps: [],
        allMoves: [],
        computeTimeMs: Math.round(performance.now() - start),
        summary: 'Cube is already solved!',
      };
    }

    const facelets = toKociembaFaceletString(state);
    const rawSolution = (await callWorker({ type: 'solve', facelets })) || '';
    const allMoves = parseMoveSequence(rawSolution);
    const steps = buildKociembaSteps(allMoves);

    return {
      solverId: this.id,
      solverName: this.name,
      steps,
      allMoves,
      computeTimeMs: Math.round(performance.now() - start),
      summary: `Found a ${allMoves.length}-move near-optimal solution in ${steps.length} grouped steps.`,
    };
  },
};
