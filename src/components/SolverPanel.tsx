import {
  BrainCircuit,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Dumbbell,
  Eye,
  FastForward,
  Gauge,
  Lightbulb,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Terminal,
  X,
} from 'lucide-react';
import React, { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { getCenterColors, parseMove } from '../core/cubeEngine';
import { ALGORITHM_PRESETS, DRILL_PRESETS, parseAlgorithmInput } from '../core/drills';
import { describeMove } from '../core/humanNotation';
import { getActivePalette } from '../core/skins';
import { Face, MoveNotation } from '../core/types';
import { useMlStore } from '../ml/useMlStore';
import { solverRegistry } from '../solvers';
import { useCubeStore } from '../store/useCubeStore';

const SPEED_OPTIONS = [0.5, 1, 1.5, 2, 3, 4] as const;

export const SolverPanel: React.FC = () => {
  const collapsed = useCubeStore((s) => s.solverPanelCollapsed);
  const setCollapsed = useCubeStore((s) => s.setSolverPanelCollapsed);
  const [activeTab, setActiveTab] = useState<'solve' | 'practice'>('solve');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [algInput, setAlgInput] = useState("R U R' U'");
  const [algError, setAlgError] = useState<string | null>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    return () => document.removeEventListener('mousedown', onPointerDown);
  }, []);

  const solvers = useSyncExternalStore(
    (cb) => solverRegistry.subscribe(cb),
    () => solverRegistry.list()
  );
  const groupedSolvers = useMemo(() => {
    const classic = solvers.filter((s) => !s.category || s.category === 'classic');
    const pretrained = solvers.filter((s) => s.category === 'pretrained-ml');
    const userMl = solvers.filter((s) => s.category === 'user-ml');
    return [
      { key: 'classic', label: 'Classic Solvers', items: classic },
      { key: 'pretrained-ml', label: 'Pretrained ML Models', items: pretrained },
      { key: 'user-ml', label: 'My Trained Models', items: userMl },
    ].filter((g) => g.items.length > 0);
  }, [solvers]);
  const cubeState = useCubeStore((s) => s.cubeState);
  const colorblindMode = useCubeStore((s) => s.colorblindMode);
  const selectedSolverId = useCubeStore((s) => s.selectedSolverId);
  const isSolved = useCubeStore((s) => s.isSolved);
  const isSolving = useCubeStore((s) => s.isSolving);
  const solverError = useCubeStore((s) => s.solverError);
  const solution = useCubeStore((s) => s.solution);
  const solutionMoveCursor = useCubeStore((s) => s.solutionMoveCursor);
  const isAutoPlaying = useCubeStore((s) => s.isAutoPlaying);
  const hint = useCubeStore((s) => s.hint);
  const animationSpeed = useCubeStore((s) => s.animationSpeed);
  const isBusy = useCubeStore((s) => s.activeMove !== null || s.moveQueue.length > 0);

  const setSelectedSolverId = useCubeStore((s) => s.setSelectedSolverId);
  const computeSolution = useCubeStore((s) => s.computeSolution);
  const clearSolution = useCubeStore((s) => s.clearSolution);
  const requestHint = useCubeStore((s) => s.requestHint);
  const revealHintMove = useCubeStore((s) => s.revealHintMove);
  const executeHintMove = useCubeStore((s) => s.executeHintMove);
  const dismissHint = useCubeStore((s) => s.dismissHint);
  const stepForward = useCubeStore((s) => s.stepForward);
  const stepBackward = useCubeStore((s) => s.stepBackward);
  const stepNextStage = useCubeStore((s) => s.stepNextStage);
  const toggleAutoPlay = useCubeStore((s) => s.toggleAutoPlay);
  const replaySolution = useCubeStore((s) => s.replaySolution);
  const setAnimationSpeed = useCubeStore((s) => s.setAnimationSpeed);
  const startDrill = useCubeStore((s) => s.startDrill);
  const runAlgorithm = useCubeStore((s) => s.runAlgorithm);
  const focusActiveGuidedMove = useCubeStore((s) => s.focusActiveGuidedMove);

  const palette = getActivePalette(colorblindMode);

  const activeSolver = useMemo(
    () => solvers.find((s) => s.id === selectedSolverId) || solvers[0],
    [solvers, selectedSolverId]
  );

  const getMoveCenterBadge = (notation: MoveNotation) => {
    const face = parseMove(notation).face;
    if (face === 'U' || face === 'D' || face === 'R' || face === 'L' || face === 'F' || face === 'B') {
      const centers = getCenterColors(cubeState);
      return palette[centers[face as Face]];
    }
    return null;
  };

  const hintMoveGuide = useMemo(() => {
    if (!hint) return null;
    return describeMove(hint.nextMove);
  }, [hint]);

  const hintCenterColor = useMemo(() => {
    if (!hint) return null;
    return getMoveCenterBadge(hint.nextMove);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hint, cubeState, colorblindMode]);

  const stepMeta = useMemo(() => {
    if (!solution) return null;
    const totalMoves = solution.allMoves.length;
    const isComplete = solutionMoveCursor >= totalMoves;

    let offset = 0;
    const ranges = solution.steps.map((step, index) => {
      const start = offset;
      const end = offset + step.moves.length;
      offset = end;
      return { step, index, start, end };
    });

    const activeRange =
      ranges.find((r) => solutionMoveCursor >= r.start && solutionMoveCursor < r.end) ||
      ranges[ranges.length - 1] ||
      null;

    const nextMove = !isComplete ? solution.allMoves[solutionMoveCursor] : null;
    const nextMoveGuide = nextMove ? describeMove(nextMove) : null;

    return {
      totalMoves,
      isComplete,
      ranges,
      activeRange,
      nextMove,
      nextMoveGuide,
      progressPct: totalMoves === 0 ? 100 : Math.round((solutionMoveCursor / totalMoves) * 100),
    };
  }, [solution, solutionMoveCursor]);

  const handleRunAlg = (mode: 'animate' | 'step-guide', customTitle?: string) => {
    const parsed = parseAlgorithmInput(algInput);
    if (!parsed.ok) {
      setAlgError(parsed.error);
      return;
    }
    setAlgError(null);
    runAlgorithm(parsed.moves, mode, customTitle ?? 'Custom Algorithm');
    if (mode === 'step-guide') {
      setActiveTab('solve');
    }
  };

  if (collapsed) {
    return (
      <aside className="fixed left-5 top-22 z-20">
        <button
          onClick={() => setCollapsed(false)}
          className="inline-flex items-center gap-2 rounded-2xl border border-white/10 bg-zinc-950/75 px-4 py-2.5 text-xs font-semibold text-zinc-100 backdrop-blur-xl shadow-2xl shadow-black/40 transition hover:bg-zinc-900/90 cursor-pointer"
        >
          <Sparkles className="h-4 w-4 text-indigo-400" />
          Solver & Drills
          <ChevronRight className="h-3.5 w-3.5 text-zinc-400" />
        </button>
      </aside>
    );
  }

  return (
    <aside className="fixed left-5 top-22 bottom-16 z-20 flex w-[340px] max-w-[calc(100vw-2.5rem)] flex-col overflow-hidden rounded-2xl border border-white/10 bg-zinc-950/75 backdrop-blur-xl shadow-2xl shadow-black/50">
      {/* Panel Header + Mode Tabs */}
      <div className="border-b border-white/10 px-3.5 pt-3 pb-2.5">
        <div className="flex items-center justify-between mb-2.5">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-indigo-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
              {activeTab === 'solve' ? 'Solver & Step Guide' : 'Drills & Algorithms'}
            </h2>
          </div>
          <button
            onClick={() => setCollapsed(true)}
            className="rounded-lg p-1 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
            title="Collapse panel"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
        </div>

        {/* 2-Tab Switcher: Solve & Hint vs Drills & Algs */}
        <div className="grid grid-cols-2 gap-1 rounded-xl bg-white/[0.04] p-1">
          <button
            type="button"
            onClick={() => setActiveTab('solve')}
            className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-[11px] font-semibold transition cursor-pointer ${
              activeTab === 'solve'
                ? 'bg-indigo-500/25 text-white ring-1 ring-indigo-400/40'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Sparkles className="h-3 w-3" />
            Solve & Hint
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('practice')}
            className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-[11px] font-semibold transition cursor-pointer ${
              activeTab === 'practice'
                ? 'bg-indigo-500/25 text-white ring-1 ring-indigo-400/40'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Dumbbell className="h-3 w-3" />
            Drills & Algs
          </button>
        </div>
      </div>

      {activeTab === 'practice' ? (
        /* Practice Drills & Algorithm Runner */
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {/* Focused Stage Drills & Patterns */}
          <div className="space-y-2">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Stage Drills & Patterns
            </h3>
            <div className="grid grid-cols-1 gap-1.5">
              {DRILL_PRESETS.map((drill) => (
                <button
                  key={drill.id}
                  type="button"
                  disabled={isBusy}
                  onClick={() => startDrill(drill.id)}
                  className="group flex flex-col items-start rounded-xl border border-white/8 bg-white/[0.03] px-3 py-2 text-left transition hover:border-indigo-400/40 hover:bg-indigo-500/10 disabled:opacity-40 cursor-pointer"
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-zinc-100 group-hover:text-white">
                      {drill.name}
                    </span>
                    <span
                      className={`rounded-full px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                        drill.category === 'stage'
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-violet-500/15 text-violet-300'
                      }`}
                    >
                      {drill.category}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[10px] leading-snug text-zinc-400">
                    {drill.description}
                  </p>
                </button>
              ))}
            </div>
          </div>

          {/* Interactive Algorithm Runner */}
          <div className="space-y-2.5 border-t border-white/10 pt-3.5">
            <div className="flex items-center gap-1.5">
              <Terminal className="h-3.5 w-3.5 text-indigo-400" />
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                Algorithm Runner
              </h3>
            </div>

            <input
              type="text"
              value={algInput}
              onChange={(e) => {
                setAlgInput(e.target.value);
                if (algError) setAlgError(null);
              }}
              placeholder="e.g. R U R' U' F2"
              className="w-full rounded-xl border border-white/12 bg-zinc-900/90 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-500 outline-none focus:border-indigo-400/60 focus:ring-2 focus:ring-indigo-500/20"
            />

            {algError && (
              <p className="text-[10px] text-red-300">{algError}</p>
            )}

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={isBusy}
                onClick={() => handleRunAlg('animate')}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-indigo-500/90 px-3 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400 disabled:opacity-40 cursor-pointer"
              >
                <Play className="h-3.5 w-3.5" />
                Run Moves
              </button>
              <button
                type="button"
                disabled={isBusy}
                onClick={() => handleRunAlg('step-guide', 'Algorithm Practice')}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-white/12 bg-white/[0.06] px-3 py-2 text-xs font-semibold text-zinc-100 transition hover:bg-white/12 disabled:opacity-40 cursor-pointer"
                title="Load into the step player with 3D turn arrows"
              >
                <Eye className="h-3.5 w-3.5 text-indigo-300" />
                Step Guide
              </button>
            </div>

            {/* Quick famous algorithm chips */}
            <div className="space-y-1.5 pt-1">
              <span className="text-[10px] font-medium text-zinc-500">Famous Algorithms</span>
              <div className="space-y-1">
                {ALGORITHM_PRESETS.map((alg) => (
                  <button
                    key={alg.id}
                    type="button"
                    onClick={() => {
                      setAlgInput(alg.notation);
                      setAlgError(null);
                    }}
                    className="flex w-full flex-col rounded-lg border border-white/6 bg-white/[0.02] px-2.5 py-1.5 text-left transition hover:border-indigo-400/35 hover:bg-white/[0.06] cursor-pointer"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-zinc-200">{alg.name}</span>
                      <span className="rounded bg-white/8 px-1.5 py-0.5 text-[9px] text-zinc-400">
                        {alg.category}
                      </span>
                    </div>
                    <code className="mt-0.5 font-mono text-[10px] text-indigo-300">
                      {alg.notation}
                    </code>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      ) : (
        /* Solve & Hint Tab */
        <>
          {/* Pluggable Solver Dropdown + Hint / Full Solution Actions */}
          <div className="space-y-3 border-b border-white/10 p-4">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <label
                  htmlFor="solver-select"
                  className="text-[11px] font-medium uppercase tracking-wider text-zinc-400"
                >
                  Solver Engine
                </label>
                {activeSolver && (
                  <span className="rounded-full bg-indigo-500/15 px-2 py-0.5 text-[10px] font-medium text-indigo-300 ring-1 ring-indigo-500/25">
                    {activeSolver.badge}
                  </span>
                )}
              </div>

              <div className="relative" ref={dropdownRef}>
                <button
                  id="solver-select"
                  type="button"
                  aria-haspopup="listbox"
                  aria-expanded={dropdownOpen}
                  onClick={() => setDropdownOpen((o) => !o)}
                  className="flex w-full items-center justify-between gap-2 rounded-xl border border-white/12 bg-zinc-900/90 px-3.5 py-2.5 text-left text-xs font-medium text-zinc-100 outline-none transition hover:border-white/20 focus:border-indigo-400/60 focus:ring-2 focus:ring-indigo-500/20 cursor-pointer"
                >
                  <span className="truncate">{activeSolver?.name}</span>
                  <ChevronDown
                    className={`h-4 w-4 shrink-0 text-zinc-400 transition-transform duration-200 ${
                      dropdownOpen ? 'rotate-180 text-indigo-300' : ''
                    }`}
                  />
                </button>

                {dropdownOpen && (
                  <div
                    role="listbox"
                    aria-labelledby="solver-select"
                    className="absolute left-0 right-0 top-full z-40 mt-1.5 max-h-80 overflow-y-auto rounded-xl border border-white/15 bg-zinc-950/95 p-1 shadow-2xl shadow-black/70 backdrop-blur-xl"
                  >
                    {groupedSolvers.map((group, gIdx) => (
                      <div key={group.key} className={gIdx > 0 ? 'mt-1 border-t border-white/10 pt-1' : ''}>
                        <div className="px-2.5 py-1 text-[9px] font-semibold uppercase tracking-wider text-zinc-500">
                          {group.label}
                        </div>
                        {group.items.map((s) => {
                          const selected = s.id === selectedSolverId;
                          return (
                            <button
                              key={s.id}
                              type="button"
                              role="option"
                              aria-selected={selected}
                              onClick={() => {
                                setSelectedSolverId(s.id);
                                setDropdownOpen(false);
                              }}
                              className={`flex w-full flex-col gap-0.5 rounded-lg px-3 py-2 text-left transition cursor-pointer ${
                                selected
                                  ? 'bg-indigo-500/20 text-white'
                                  : 'text-zinc-200 hover:bg-white/[0.07]'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="truncate text-xs font-semibold">{s.name}</span>
                                <span
                                  className={`shrink-0 rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                                    s.category === 'user-ml'
                                      ? 'bg-emerald-500/20 text-emerald-200'
                                      : s.category === 'pretrained-ml'
                                        ? 'bg-cyan-500/20 text-cyan-200'
                                        : 'bg-white/10 text-indigo-200'
                                  }`}
                                >
                                  {s.badge}
                                </span>
                              </div>
                              <span className="line-clamp-2 text-[10px] leading-snug text-zinc-400">
                                {s.description}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    ))}
                    <div className="mt-1 border-t border-white/10 pt-1">
                      <button
                        type="button"
                        onClick={() => {
                          setDropdownOpen(false);
                          useMlStore.getState().openLab();
                        }}
                        className="flex w-full items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-semibold text-cyan-300 transition hover:bg-cyan-500/15 cursor-pointer"
                      >
                        <BrainCircuit className="h-3.5 w-3.5" />
                        Train a custom model in ML Lab →
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {activeSolver && (
                <p className="text-[11px] leading-relaxed text-zinc-400">{activeSolver.description}</p>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={requestHint}
                disabled={isSolved || isSolving || isBusy}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-amber-400/35 bg-amber-500/15 px-3 py-2.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25 active:scale-[0.99] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                title="Get a single next-step learning hint without revealing the whole solution (Key: H)"
              >
                <Lightbulb className="h-3.5 w-3.5 text-amber-300" />
                Get Hint
              </button>

              <button
                onClick={computeSolution}
                disabled={isSolved || isSolving || isBusy}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-gradient-to-r from-indigo-500 to-violet-500 px-3 py-2.5 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:from-indigo-400 hover:to-violet-400 active:scale-[0.99] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
              >
                {isSolving ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Solving…
                  </>
                ) : (
                  <>
                    <Sparkles className="h-3.5 w-3.5" />
                    {solution ? 'Re-solve' : 'Full Solve'}
                  </>
                )}
              </button>

              {(solution || hint) && (
                <button
                  onClick={() => {
                    clearSolution();
                    dismissHint();
                  }}
                  className="rounded-xl border border-white/10 bg-white/5 p-2.5 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
                  title="Dismiss current guide"
                >
                  <X className="h-4 w-4" />
                </button>
              )}
            </div>

            {solverError && (
              <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
                {solverError}
              </div>
            )}
          </div>

          {hint && hintMoveGuide ? (
            <div className="flex flex-1 flex-col justify-between p-4">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-amber-300 ring-1 ring-amber-400/30">
                    <Lightbulb className="h-3 w-3" />
                    Hint · {hint.stage}
                  </span>
                  <span className="text-[10px] font-mono text-zinc-400">
                    ~{hint.remainingMoves} moves left
                  </span>
                </div>

                <div className="rounded-xl border border-amber-400/25 bg-amber-500/[0.06] p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-xs font-semibold text-white">{hint.title}</h3>
                    {hint.algorithmName && hint.moveRevealed && (
                      <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">
                        {hint.algorithmName}
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] leading-relaxed text-zinc-300">{hint.explanation}</p>
                  <div className="flex items-center justify-between gap-2 pt-0.5">
                    <p className="text-[10px] text-amber-200/75">
                      {hint.moveRevealed
                        ? 'Follow the unlatched slice & white ribbon arrows.'
                        : 'The target slice is gently unlatched on the 3D cube.'}
                    </p>
                    <button
                      type="button"
                      onClick={focusActiveGuidedMove}
                      className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-white/12 bg-white/[0.06] px-2 py-1 text-[10px] font-semibold text-zinc-200 transition hover:bg-white/15 hover:text-white cursor-pointer"
                      title="Orbit camera to frame this move cleanly (Key: G)"
                    >
                      <Crosshair className="h-3 w-3 text-amber-300" />
                      Focus
                    </button>
                  </div>
                </div>

                {!hint.moveRevealed ? (
                  <button
                    onClick={revealHintMove}
                    className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/12 bg-white/[0.06] px-3.5 py-2.5 text-xs font-semibold text-zinc-100 transition hover:bg-white/12 cursor-pointer"
                  >
                    <Eye className="h-3.5 w-3.5 text-amber-300" />
                    Reveal Next Move & 3D Arrow
                  </button>
                ) : (
                  <div className="space-y-2.5">
                    <div className="flex items-center gap-3 rounded-xl border border-amber-400/35 bg-zinc-950/85 p-3">
                      <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-amber-500/20 font-mono text-base font-bold text-amber-200 ring-1 ring-amber-400/40">
                        {hintMoveGuide.notation}
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          {hintCenterColor && (
                            <span
                              className="h-2.5 w-2.5 shrink-0 rounded-full ring-1 ring-white/30"
                              style={{ backgroundColor: hintCenterColor.hex }}
                            />
                          )}
                          <p className="text-[11px] font-semibold text-white truncate">
                            {hintCenterColor ? `${hintCenterColor.name} face` : hintMoveGuide.faceName}{' '}
                            · {hintMoveGuide.directionLabel}
                          </p>
                        </div>
                        <p className="mt-0.5 text-[11px] leading-snug text-zinc-400">
                          {hintMoveGuide.instruction}
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        onClick={executeHintMove}
                        disabled={isBusy}
                        className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-amber-500/90 px-3 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400 disabled:opacity-40 cursor-pointer"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Do This Move
                      </button>
                      <button
                        onClick={dismissHint}
                        className="rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-xs font-medium text-zinc-300 transition hover:bg-white/10 hover:text-white cursor-pointer"
                      >
                        I&apos;ll try it
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <button
                onClick={computeSolution}
                disabled={isBusy || isSolving}
                className="mt-4 w-full rounded-xl border border-white/10 bg-white/[0.03] py-2 text-[11px] font-medium text-zinc-400 transition hover:bg-white/[0.08] hover:text-zinc-200 cursor-pointer"
              >
                Want the whole walkthrough? Show Full Solution →
              </button>
            </div>
          ) : solution && stepMeta ? (
            <div className="flex min-h-0 flex-1 flex-col">
              <div className="space-y-3 border-b border-white/10 px-4 py-3">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-medium text-zinc-300">
                    Move <span className="font-mono text-white">{solutionMoveCursor}</span> /{' '}
                    <span className="font-mono text-zinc-400">{stepMeta.totalMoves}</span>
                  </span>
                  <span className="text-zinc-500">{solution.computeTimeMs}ms</span>
                </div>

                <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400 transition-all duration-300"
                    style={{ width: `${stepMeta.progressPct}%` }}
                  />
                </div>

                <div className="flex items-center gap-1.5">
                  {stepMeta.isComplete ? (
                    <button
                      onClick={replaySolution}
                      className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-emerald-500/90 px-3 py-2 text-xs font-semibold text-zinc-950 shadow-md shadow-emerald-500/20 transition hover:bg-emerald-400 active:scale-[0.99] cursor-pointer"
                      title="Rewind and replay the full solve end-to-end"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Replay Full Solve
                    </button>
                  ) : (
                    <button
                      onClick={toggleAutoPlay}
                      className={`flex flex-1 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-xs font-semibold transition active:scale-[0.99] cursor-pointer ${
                        isAutoPlaying
                          ? 'bg-amber-500/90 text-zinc-950 shadow-md shadow-amber-500/20 hover:bg-amber-400'
                          : 'bg-emerald-500/90 text-zinc-950 shadow-md shadow-emerald-500/20 hover:bg-emerald-400'
                      }`}
                      title="Play / Pause full solve end-to-end (Space)"
                    >
                      {isAutoPlaying ? (
                        <>
                          <Pause className="h-3.5 w-3.5" />
                          Pause
                        </>
                      ) : (
                        <>
                          <Play className="h-3.5 w-3.5" />
                          {solutionMoveCursor > 0 ? 'Resume Solve' : 'Play Full Solve'}
                        </>
                      )}
                    </button>
                  )}

                  <button
                    onClick={stepBackward}
                    disabled={solutionMoveCursor <= 0 || isBusy}
                    className="rounded-xl border border-white/10 bg-white/5 p-2 text-zinc-200 transition hover:bg-white/10 disabled:opacity-35 cursor-pointer disabled:cursor-not-allowed"
                    title="Previous move ([)"
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </button>

                  <button
                    onClick={stepForward}
                    disabled={stepMeta.isComplete || isBusy}
                    className="rounded-xl border border-white/10 bg-white/5 p-2 text-zinc-200 transition hover:bg-white/10 disabled:opacity-35 cursor-pointer disabled:cursor-not-allowed"
                    title="Next move (])"
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>

                  <button
                    onClick={stepNextStage}
                    disabled={stepMeta.isComplete || isBusy}
                    className="rounded-xl border border-white/10 bg-white/5 p-2 text-zinc-200 transition hover:bg-white/10 disabled:opacity-35 cursor-pointer disabled:cursor-not-allowed"
                    title="Execute rest of current step"
                  >
                    <FastForward className="h-4 w-4" />
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1 text-[10px] font-medium uppercase tracking-wider text-zinc-400">
                    <Gauge className="h-3 w-3 text-indigo-400" />
                    Speed
                  </span>
                  <div className="flex items-center gap-1" role="group" aria-label="Playback speed">
                    {SPEED_OPTIONS.map((spd) => {
                      const active = animationSpeed === spd;
                      return (
                        <button
                          key={spd}
                          type="button"
                          onClick={() => setAnimationSpeed(spd)}
                          className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold transition cursor-pointer ${
                            active
                              ? 'bg-indigo-500/30 text-indigo-200 ring-1 ring-indigo-400/50'
                              : 'bg-white/[0.05] text-zinc-400 hover:bg-white/10 hover:text-zinc-200'
                          }`}
                        >
                          {spd}×
                        </button>
                      );
                    })}
                  </div>
                </div>

                {isAutoPlaying && (
                  <p className="text-[10px] text-amber-200/80">
                    Playing E2E solve — press Space, Pause, or turn any face to interrupt and take over.
                  </p>
                )}
              </div>

              <div className="border-b border-white/10 bg-indigo-500/[0.07] px-4 py-3.5">
                {stepMeta.isComplete ? (
                  <div className="flex items-center gap-2.5 text-emerald-300">
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-500/20 ring-1 ring-emerald-500/40">
                      <Check className="h-4 w-4" />
                    </div>
                    <div>
                      <p className="text-xs font-semibold">Sequence Complete!</p>
                      <p className="text-[11px] text-emerald-200/75">
                        Click Replay Full Solve above to watch it again at any speed.
                      </p>
                    </div>
                  </div>
                ) : (
                  stepMeta.activeRange &&
                  stepMeta.nextMoveGuide && (
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                          {stepMeta.activeRange.step.stage}
                        </span>
                        {stepMeta.activeRange.step.algorithmName && (
                          <span className="rounded bg-white/8 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                            {stepMeta.activeRange.step.algorithmName}
                          </span>
                        )}
                      </div>

                      <div>
                        <h3 className="text-xs font-semibold text-white">
                          {stepMeta.activeRange.step.title}
                        </h3>
                        <p className="mt-0.5 text-[11px] leading-relaxed text-zinc-300">
                          {stepMeta.activeRange.step.explanation}
                        </p>
                      </div>

                      <div className="flex items-center gap-2.5 rounded-xl border border-indigo-400/30 bg-zinc-950/80 p-2.5">
                        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-indigo-500/20 font-mono text-base font-bold text-indigo-200 ring-1 ring-indigo-400/40">
                          {stepMeta.nextMoveGuide.notation}
                        </div>
                        <div className="min-w-0 flex-1">
                          <p className="text-[11px] font-semibold text-white">
                            {stepMeta.nextMoveGuide.faceName} · {stepMeta.nextMoveGuide.directionLabel}
                          </p>
                          <p className="text-[11px] leading-snug text-zinc-400">
                            {stepMeta.nextMoveGuide.instruction}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={focusActiveGuidedMove}
                          className="inline-flex shrink-0 flex-col items-center justify-center gap-0.5 rounded-lg border border-white/12 bg-white/[0.06] px-2 py-1.5 text-[10px] font-semibold text-zinc-200 transition hover:bg-white/15 hover:text-white cursor-pointer"
                          title="Orbit camera to frame this move cleanly (Key: G)"
                        >
                          <Crosshair className="h-3.5 w-3.5 text-indigo-300" />
                          Focus
                        </button>
                      </div>
                    </div>
                  )
                )}
              </div>

              <div className="flex-1 overflow-y-auto px-3 py-2.5 space-y-1.5">
                {stepMeta.ranges.map(({ step, index, start, end }) => {
                  const done = solutionMoveCursor >= end;
                  const isCurrent = solutionMoveCursor >= start && solutionMoveCursor < end;
                  return (
                    <div
                      key={step.id}
                      className={`rounded-xl border px-3 py-2 transition ${
                        isCurrent
                          ? 'border-indigo-400/40 bg-indigo-500/12'
                          : done
                            ? 'border-white/5 bg-white/[0.02] opacity-55'
                            : 'border-white/8 bg-white/[0.03]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span
                            className={`flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-full text-[10px] font-semibold ${
                              done
                                ? 'bg-emerald-500/25 text-emerald-300'
                                : isCurrent
                                  ? 'bg-indigo-500 text-white'
                                  : 'bg-white/10 text-zinc-400'
                            }`}
                          >
                            {done ? <Check className="h-2.5 w-2.5" /> : index + 1}
                          </span>
                          <span className="truncate text-[11px] font-medium text-zinc-100">
                            {step.title}
                          </span>
                        </div>
                        <span className="shrink-0 text-[10px] text-zinc-500">{step.stage}</span>
                      </div>

                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {step.moves.map((m, mIdx) => {
                          const globalIdx = start + mIdx;
                          const moveDone = globalIdx < solutionMoveCursor;
                          const moveCurrent = globalIdx === solutionMoveCursor;
                          return (
                            <span
                              key={`${step.id}-${mIdx}`}
                              className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                                moveCurrent
                                  ? 'bg-indigo-500 text-white shadow-sm shadow-indigo-500/40'
                                  : moveDone
                                    ? 'bg-emerald-500/15 text-emerald-300/80 line-through'
                                    : 'bg-white/8 text-zinc-300'
                              }`}
                            >
                              {m}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center px-6 text-center">
              <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl border border-white/10 bg-white/5 text-indigo-400">
                <Lightbulb className="h-5 w-5" />
              </div>
              <p className="text-xs font-medium text-zinc-200">
                {isSolved ? 'Cube is currently solved' : 'Ready to learn or solve'}
              </p>
              <p className="mt-1 text-[11px] leading-relaxed text-zinc-400">
                {isSolved
                  ? 'Click Scramble, try a stage drill in Drills & Algs, or drag any face with left-click.'
                  : 'Click Get Hint (H) for a spoiler-free next-step nudge, or Full Solve for 3D turn arrows and E2E playback.'}
              </p>
            </div>
          )}
        </>
      )}
    </aside>
  );
};
