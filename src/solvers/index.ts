import { beginnerSolver } from './beginnerSolver';
import { cfopSolver } from './cfopSolver';
import { kociembaSolver } from './kociembaSolver';
import { solverRegistry } from './registry';

// Register built-in pluggable solvers
solverRegistry.register(kociembaSolver);
solverRegistry.register(cfopSolver);
solverRegistry.register(beginnerSolver);

export { solverRegistry } from './registry';
export { kociembaSolver } from './kociembaSolver';
export { cfopSolver } from './cfopSolver';
export { beginnerSolver } from './beginnerSolver';
export type { SolverPlugin, SolverResult, SolverStep } from './types';
