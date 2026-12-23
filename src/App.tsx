import React, { Suspense, useEffect } from 'react';
import { AngleSelector } from './components/AngleSelector';
import { CubeNet2D } from './components/CubeNet2D';
import { Scene } from './components/Scene';
import { ShortcutOverlay } from './components/ShortcutOverlay';
import { SolverPanel } from './components/SolverPanel';
import { TopBar } from './components/TopBar';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';
import { bootstrapMlSolvers } from './ml/mlSolverAdapter';
import { useMlStore } from './ml/useMlStore';
import { solverRegistry } from './solvers';
import { useCubeStore } from './store/useCubeStore';

const MlLabWorkspace = React.lazy(() => import('./ml/components/MlLabWorkspace'));

export const App: React.FC = () => {
  useKeyboardShortcuts();
  const mlLabOpen = useMlStore((s) => s.isOpen);

  // Hydrate shared cube state / algorithm / skin from URL hash on initial load or hash navigation
  useEffect(() => {
    const syncHash = () => {
      if (window.location.hash) {
        useCubeStore.getState().applyShareHash(window.location.hash);
      }
    };
    syncHash();
    window.addEventListener('hashchange', syncHash);
    return () => window.removeEventListener('hashchange', syncHash);
  }, []);

  // Warm up Kociemba Web Worker pruning tables silently in the background on startup
  useEffect(() => {
    const kociemba = solverRegistry.get('kociemba');
    if (kociemba?.warmup) {
      kociemba.warmup().catch(() => {
        // Non-fatal; solver will initialize on-demand if warmup fails
      });
    }
  }, []);

  // Register embedded pretrained ML models (tiny manifest.json) + saved IndexedDB models
  useEffect(() => {
    bootstrapMlSolvers().catch(() => {
      // Non-fatal if static manifest or IndexedDB is unavailable
    });
  }, []);

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-[#090b10]">
      <Scene />
      <TopBar />
      <SolverPanel />
      {mlLabOpen && (
        <Suspense fallback={null}>
          <MlLabWorkspace />
        </Suspense>
      )}
      <CubeNet2D />
      <AngleSelector />
      <ShortcutOverlay />
    </main>
  );
};

export default App;
