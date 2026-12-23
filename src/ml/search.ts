import {
  applyFaceletMoveByIndex,
  FaceletArray,
  getActionMoves,
  getInverseActionIndex,
  hashFacelets,
  isFaceletsSolved,
  simplifyMoves,
} from '../core/cubeEngine';
import { MoveNotation } from '../core/types';
import { SearchConfig, SearchResult } from './types';

export interface ModelEvaluator {
  actionSpace: 12 | 18;
  /** Predict move probabilities (length = actionSpace) for each state in a batch */
  predictPolicyBatch?: (states: FaceletArray[]) => Promise<Float32Array[]>;
  /** Predict estimated cost-to-go / distance h(s) >= 0 for each state in a batch */
  predictValueBatch?: (states: FaceletArray[]) => Promise<Float32Array>;
}

interface SearchNode {
  state: FaceletArray;
  hash: string;
  g: number;
  score: number;
  parent: SearchNode | null;
  moveIdx: number;
}

function reconstructMoves(node: SearchNode, actionSpace: 12 | 18): MoveNotation[] {
  const actionMoves = getActionMoves(actionSpace);
  const rev: MoveNotation[] = [];
  let cur: SearchNode | null = node;
  while (cur && cur.parent !== null) {
    rev.push(actionMoves[cur.moveIdx]);
    cur = cur.parent;
  }
  rev.reverse();
  return simplifyMoves(rev);
}

/** Tiny binary min-heap for Batch Weighted A* */
class MinHeap {
  private items: SearchNode[] = [];
  get size(): number {
    return this.items.length;
  }
  push(node: SearchNode) {
    this.items.push(node);
    let idx = this.items.length - 1;
    while (idx > 0) {
      const parent = (idx - 1) >> 1;
      if (this.items[parent].score <= this.items[idx].score) break;
      const tmp = this.items[parent];
      this.items[parent] = this.items[idx];
      this.items[idx] = tmp;
      idx = parent;
    }
  }
  pop(): SearchNode | undefined {
    if (this.items.length === 0) return undefined;
    const top = this.items[0];
    const last = this.items.pop()!;
    if (this.items.length > 0) {
      this.items[0] = last;
      let idx = 0;
      const len = this.items.length;
      while (true) {
        const left = (idx << 1) + 1;
        const right = left + 1;
        let smallest = idx;
        if (left < len && this.items[left].score < this.items[smallest].score) smallest = left;
        if (right < len && this.items[right].score < this.items[smallest].score) smallest = right;
        if (smallest === idx) break;
        const tmp = this.items[idx];
        this.items[idx] = this.items[smallest];
        this.items[smallest] = tmp;
        idx = smallest;
      }
    }
    return top;
  }
}

/**
 * Runs model-guided search (Greedy, Batched Beam Search, or Batch Weighted A*)
 * with hard node/time limits so browser inference stays snappy.
 */
export async function searchSolution(
  startState: FaceletArray,
  evaluator: ModelEvaluator,
  config: SearchConfig
): Promise<SearchResult> {
  const startTime = performance.now();
  if (isFaceletsSolved(startState)) {
    return { solved: true, moves: [], nodesExpanded: 0, elapsedMs: 0, bestHeuristic: 0 };
  }

  const hasPolicy = Boolean(evaluator.predictPolicyBatch);
  const hasValue = Boolean(evaluator.predictValueBatch);

  if (!hasPolicy && !hasValue) {
    throw new Error('ModelEvaluator must provide predictPolicyBatch and/or predictValueBatch');
  }

  // Fallback gracefully if requested strategy needs a head the model doesn't have
  const effectiveStrategy =
    config.strategy === 'weighted-astar' && !hasValue
      ? 'beam'
      : config.strategy;

  if (effectiveStrategy === 'greedy') {
    return runGreedy(startState, evaluator, config, startTime);
  }
  if (effectiveStrategy === 'weighted-astar' && hasValue) {
    return runWeightedAStar(startState, evaluator, config, startTime);
  }
  return runBeamSearch(startState, evaluator, config, startTime);
}

async function runGreedy(
  startState: FaceletArray,
  evaluator: ModelEvaluator,
  config: SearchConfig,
  startTime: number
): Promise<SearchResult> {
  const { actionSpace } = evaluator;
  const actionMoves = getActionMoves(actionSpace);
  const visited = new Set<string>([hashFacelets(startState)]);
  const moves: MoveNotation[] = [];
  let current: FaceletArray = new Uint8Array(startState);
  let prevMove = -1;
  let nodesExpanded = 0;
  let bestHeuristic = Infinity;

  for (let step = 0; step < config.maxDepth; step++) {
    if (performance.now() - startTime > config.maxTimeMs) break;

    let bestMove = -1;
    let bestNext: FaceletArray | null = null;

    if (evaluator.predictPolicyBatch) {
      const [probs] = await evaluator.predictPolicyBatch([current]);
      nodesExpanded++;
      // Sort actions by descending probability
      const order = Array.from({ length: actionSpace }, (_, i) => i).sort(
        (a, b) => probs[b] - probs[a]
      );
      for (const a of order) {
        if (prevMove >= 0 && getInverseActionIndex(prevMove, actionSpace) === a) continue;
        const cand = applyFaceletMoveByIndex(current, a, actionSpace);
        if (isFaceletsSolved(cand)) {
          moves.push(actionMoves[a]);
          return {
            solved: true,
            moves: simplifyMoves(moves),
            nodesExpanded,
            elapsedMs: Math.round(performance.now() - startTime),
            bestHeuristic: 0,
          };
        }
        const h = hashFacelets(cand);
        if (!visited.has(h)) {
          bestMove = a;
          bestNext = cand;
          visited.add(h);
          break;
        }
      }
    } else if (evaluator.predictValueBatch) {
      const candidates: { move: number; state: FaceletArray; hash: string }[] = [];
      for (let a = 0; a < actionSpace; a++) {
        if (prevMove >= 0 && getInverseActionIndex(prevMove, actionSpace) === a) continue;
        const cand = applyFaceletMoveByIndex(current, a, actionSpace);
        if (isFaceletsSolved(cand)) {
          moves.push(actionMoves[a]);
          return {
            solved: true,
            moves: simplifyMoves(moves),
            nodesExpanded: nodesExpanded + 1,
            elapsedMs: Math.round(performance.now() - startTime),
            bestHeuristic: 0,
          };
        }
        const h = hashFacelets(cand);
        if (!visited.has(h)) candidates.push({ move: a, state: cand, hash: h });
      }
      if (candidates.length === 0) break;
      const values = await evaluator.predictValueBatch(candidates.map((c) => c.state));
      nodesExpanded += candidates.length;
      let minVal = Infinity;
      for (let i = 0; i < candidates.length; i++) {
        if (values[i] < minVal) {
          minVal = values[i];
          bestMove = candidates[i].move;
          bestNext = candidates[i].state;
        }
      }
      if (bestNext) {
        bestHeuristic = Math.min(bestHeuristic, minVal);
        visited.add(hashFacelets(bestNext));
      }
    }

    if (bestMove === -1 || !bestNext) break;
    moves.push(actionMoves[bestMove]);
    current = bestNext;
    prevMove = bestMove;
  }

  return {
    solved: false,
    moves: [],
    nodesExpanded,
    elapsedMs: Math.round(performance.now() - startTime),
    bestHeuristic: Number.isFinite(bestHeuristic) ? bestHeuristic : config.maxDepth,
  };
}

async function runBeamSearch(
  startState: FaceletArray,
  evaluator: ModelEvaluator,
  config: SearchConfig,
  startTime: number
): Promise<SearchResult> {
  const { actionSpace } = evaluator;
  const beamWidth = Math.max(2, config.beamWidth);
  const visited = new Set<string>([hashFacelets(startState)]);

  let frontier: SearchNode[] = [
    {
      state: new Uint8Array(startState),
      hash: hashFacelets(startState),
      g: 0,
      score: 0,
      parent: null,
      moveIdx: -1,
    },
  ];

  let nodesExpanded = 0;
  let bestHeuristic = Infinity;

  for (let depth = 0; depth < config.maxDepth; depth++) {
    if (frontier.length === 0) break;
    if (nodesExpanded >= config.maxNodes || performance.now() - startTime > config.maxTimeMs) break;

    const candidates: SearchNode[] = [];

    if (evaluator.predictPolicyBatch) {
      // EfficientCube-style batched policy beam search: evaluate entire frontier in 1 batch!
      const probsList = await evaluator.predictPolicyBatch(frontier.map((n) => n.state));
      nodesExpanded += frontier.length;

      for (let i = 0; i < frontier.length; i++) {
        const parent = frontier[i];
        const probs = probsList[i];
        const invPrev =
          parent.moveIdx >= 0 ? getInverseActionIndex(parent.moveIdx, actionSpace) : -1;

        for (let a = 0; a < actionSpace; a++) {
          if (a === invPrev) continue;
          const nextState = applyFaceletMoveByIndex(parent.state, a, actionSpace);
          const child: SearchNode = {
            state: nextState,
            hash: '',
            g: parent.g + 1,
            // Accumulate log-probability (higher is better -> negate so lower score is better)
            score: parent.score - Math.log(Math.max(1e-6, probs[a])),
            parent,
            moveIdx: a,
          };

          if (isFaceletsSolved(nextState)) {
            return {
              solved: true,
              moves: reconstructMoves(child, actionSpace),
              nodesExpanded,
              elapsedMs: Math.round(performance.now() - startTime),
              bestHeuristic: 0,
            };
          }

          const h = hashFacelets(nextState);
          if (visited.has(h)) continue;
          visited.add(h);
          child.hash = h;
          candidates.push(child);
        }
      }
    } else if (evaluator.predictValueBatch) {
      // Value-guided beam search
      for (const parent of frontier) {
        const invPrev =
          parent.moveIdx >= 0 ? getInverseActionIndex(parent.moveIdx, actionSpace) : -1;
        for (let a = 0; a < actionSpace; a++) {
          if (a === invPrev) continue;
          const nextState = applyFaceletMoveByIndex(parent.state, a, actionSpace);
          const child: SearchNode = {
            state: nextState,
            hash: '',
            g: parent.g + 1,
            score: 0,
            parent,
            moveIdx: a,
          };
          if (isFaceletsSolved(nextState)) {
            return {
              solved: true,
              moves: reconstructMoves(child, actionSpace),
              nodesExpanded: nodesExpanded + 1,
              elapsedMs: Math.round(performance.now() - startTime),
              bestHeuristic: 0,
            };
          }
          const h = hashFacelets(nextState);
          if (visited.has(h)) continue;
          visited.add(h);
          child.hash = h;
          candidates.push(child);
        }
      }
      if (candidates.length === 0) break;
      const values = await evaluator.predictValueBatch(candidates.map((c) => c.state));
      nodesExpanded += candidates.length;
      for (let i = 0; i < candidates.length; i++) {
        candidates[i].score = values[i];
        if (values[i] < bestHeuristic) bestHeuristic = values[i];
      }
    }

    candidates.sort((a, b) => a.score - b.score);
    frontier = candidates.slice(0, beamWidth);
  }

  return {
    solved: false,
    moves: [],
    nodesExpanded,
    elapsedMs: Math.round(performance.now() - startTime),
    bestHeuristic: Number.isFinite(bestHeuristic) ? bestHeuristic : config.maxDepth,
  };
}

async function runWeightedAStar(
  startState: FaceletArray,
  evaluator: ModelEvaluator,
  config: SearchConfig,
  startTime: number
): Promise<SearchResult> {
  const { actionSpace } = evaluator;
  const weight = config.astarWeight;
  const open = new MinHeap();
  const bestG = new Map<string, number>();

  const rootHash = hashFacelets(startState);
  bestG.set(rootHash, 0);
  open.push({
    state: new Uint8Array(startState),
    hash: rootHash,
    g: 0,
    score: 0,
    parent: null,
    moveIdx: -1,
  });

  const batchExpand = Math.min(32, Math.max(8, Math.floor(config.beamWidth / 2)));
  let nodesExpanded = 0;
  let bestHeuristic = Infinity;

  while (
    open.size > 0 &&
    nodesExpanded < config.maxNodes &&
    performance.now() - startTime <= config.maxTimeMs
  ) {
    const popped: SearchNode[] = [];
    while (popped.length < batchExpand && open.size > 0) {
      const n = open.pop()!;
      if (n.g >= config.maxDepth) continue;
      popped.push(n);
    }
    if (popped.length === 0) break;

    const children: SearchNode[] = [];
    for (const parent of popped) {
      const invPrev =
        parent.moveIdx >= 0 ? getInverseActionIndex(parent.moveIdx, actionSpace) : -1;
      for (let a = 0; a < actionSpace; a++) {
        if (a === invPrev) continue;
        const nextState = applyFaceletMoveByIndex(parent.state, a, actionSpace);
        const child: SearchNode = {
          state: nextState,
          hash: '',
          g: parent.g + 1,
          score: 0,
          parent,
          moveIdx: a,
        };
        if (isFaceletsSolved(nextState)) {
          return {
            solved: true,
            moves: reconstructMoves(child, actionSpace),
            nodesExpanded: nodesExpanded + 1,
            elapsedMs: Math.round(performance.now() - startTime),
            bestHeuristic: 0,
          };
        }
        const h = hashFacelets(nextState);
        const prevG = bestG.get(h);
        if (prevG !== undefined && prevG <= child.g) continue;
        bestG.set(h, child.g);
        child.hash = h;
        children.push(child);
      }
    }

    if (children.length === 0) continue;
    const hVals = await evaluator.predictValueBatch!(children.map((c) => c.state));
    nodesExpanded += children.length;

    for (let i = 0; i < children.length; i++) {
      const hv = Math.max(0, hVals[i]);
      if (hv < bestHeuristic) bestHeuristic = hv;
      children[i].score = children[i].g + weight * hv;
      open.push(children[i]);
    }
  }

  return {
    solved: false,
    moves: [],
    nodesExpanded,
    elapsedMs: Math.round(performance.now() - startTime),
    bestHeuristic: Number.isFinite(bestHeuristic) ? bestHeuristic : config.maxDepth,
  };
}
