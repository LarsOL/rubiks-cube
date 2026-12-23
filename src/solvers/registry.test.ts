import { afterEach, describe, expect, it } from 'vitest';
import { createSolvedCube } from '../core/cubeEngine';
import { solverRegistry, SolverPlugin } from './index';

describe('solverRegistry (pluggable solver architecture)', () => {
  const customId = 'test-custom-plugin';

  afterEach(() => {
    solverRegistry.unregister(customId);
  });

  it('registers, retrieves, lists, and executes custom solver plugins', async () => {
    const customPlugin: SolverPlugin = {
      id: customId,
      name: 'Mock CFOP Plugin',
      badge: 'Test',
      description: 'Custom test solver plugin',
      async solve() {
        return {
          solverId: customId,
          solverName: 'Mock CFOP Plugin',
          steps: [
            {
              id: 'mock-1',
              stage: 'Test Stage',
              title: 'Mock Turn',
              explanation: 'Rotate Right face clockwise.',
              moves: ['R'],
            },
          ],
          allMoves: ['R'],
          computeTimeMs: 1,
          summary: 'Mock solve',
        };
      },
    };

    solverRegistry.register(customPlugin);

    expect(solverRegistry.get(customId)).toBe(customPlugin);
    expect(solverRegistry.list().some((p) => p.id === customId)).toBe(true);

    const res = await solverRegistry.get(customId)!.solve(createSolvedCube());
    expect(res.solverId).toBe(customId);
    expect(res.allMoves).toEqual(['R']);

    solverRegistry.unregister(customId);
    expect(solverRegistry.get(customId)).toBeUndefined();
  });

  it('always returns a valid default solver from built-in plugins', () => {
    const def = solverRegistry.getDefault();
    expect(def.id).toBe('kociemba');
    expect(solverRegistry.list().length).toBeGreaterThanOrEqual(2);
  });
});
