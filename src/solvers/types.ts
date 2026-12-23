import { CubeState, MoveNotation } from '../core/types';

/**
 * A single executable step in a solver's plan.
 * The UI translates each step into visual highlights, human instructions,
 * and animated moves on the 3D cube.
 */
export interface SolverStep {
  /** Unique step ID within a solution */
  id: string;
  /** High-level stage/phase title, e.g. "White Cross", "Middle Layer", "Phase 1" */
  stage: string;
  /** Short human-readable title for this specific sub-goal */
  title: string;
  /** Clear human explanation of what this step accomplishes and how to execute it */
  explanation: string;
  /** Atomic Singmaster moves to execute for this step */
  moves: MoveNotation[];
  /** Optional named algorithm hint, e.g. "Sune", "Niklas", "Right Insert" */
  algorithmName?: string;
}

export interface SolverResult {
  solverId: string;
  solverName: string;
  steps: SolverStep[];
  /** Flattened sequence of all moves across all steps */
  allMoves: MoveNotation[];
  /** Time taken to compute the solution in milliseconds */
  computeTimeMs: number;
  /** Short summary note shown in the UI */
  summary: string;
}

export type SolverCategory = 'classic' | 'pretrained-ml' | 'user-ml';

/**
 * Pluggable Solver Plugin interface.
 * Implement this interface and register it with `solverRegistry.register(...)`
 * to automatically expose a new solver in the UI dropdown and step-by-step guide.
 */
export interface SolverPlugin {
  /** Unique stable identifier */
  id: string;
  /** Display name shown in the Solver dropdown */
  name: string;
  /** Grouping category in the Solver dropdown (defaults to 'classic') */
  category?: SolverCategory;
  /** Short badge text, e.g. "~20 moves" or "Human-friendly" */
  badge: string;
  /** Description shown below the dropdown or in tooltips */
  description: string;
  /** Optional warm-up hook (e.g. initializing Kociemba pruning tables in background) */
  warmup?: () => Promise<void>;
  /** Compute a step-by-step solution from the given cube state */
  solve: (state: CubeState) => Promise<SolverResult>;
}
