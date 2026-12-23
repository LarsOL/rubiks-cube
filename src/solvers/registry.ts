import { SolverPlugin } from './types';

type RegistryListener = () => void;

class SolverRegistry {
  private plugins = new Map<string, SolverPlugin>();
  private listeners = new Set<RegistryListener>();
  private snapshot: SolverPlugin[] = [];

  private notify() {
    this.snapshot = Array.from(this.plugins.values());
    this.listeners.forEach((fn) => fn());
  }

  register(plugin: SolverPlugin): void {
    this.plugins.set(plugin.id, plugin);
    this.notify();
  }

  unregister(id: string): void {
    if (this.plugins.delete(id)) {
      this.notify();
    }
  }

  get(id: string): SolverPlugin | undefined {
    return this.plugins.get(id);
  }

  list(): SolverPlugin[] {
    return this.snapshot;
  }

  subscribe(listener: RegistryListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  getDefault(): SolverPlugin {
    if (this.snapshot.length === 0) {
      throw new Error('No solvers have been registered.');
    }
    return this.snapshot[0];
  }
}

export const solverRegistry = new SolverRegistry();
