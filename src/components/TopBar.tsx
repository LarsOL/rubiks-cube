import {
  Accessibility,
  Box,
  BrainCircuit,
  Check,
  CheckCircle2,
  ChevronDown,
  Grid2x2,
  History,
  Keyboard,
  Palette,
  Redo2,
  RotateCcw,
  Share2,
  Shuffle,
  Undo2,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import React, { useEffect, useRef, useState } from 'react';
import { buildFullShareUrl } from '../core/shareUrl';
import { CUBE_SKINS, TILE_SYMBOLS } from '../core/skins';
import { useMlStore } from '../ml/useMlStore';
import { useCubeStore } from '../store/useCubeStore';

const SCRAMBLE_DEPTH_PRESETS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20] as const;

export const TopBar: React.FC = () => {
  const [historyOpen, setHistoryOpen] = useState(false);
  const [themeOpen, setThemeOpen] = useState(false);
  const [scrambleMenuOpen, setScrambleMenuOpen] = useState(false);
  const [copiedShare, setCopiedShare] = useState(false);
  const historyRef = useRef<HTMLDivElement>(null);
  const themeRef = useRef<HTMLDivElement>(null);
  const scrambleRef = useRef<HTMLDivElement>(null);

  const cubeState = useCubeStore((s) => s.cubeState);
  const isSolved = useCubeStore((s) => s.isSolved);
  const moveCount = useCubeStore((s) => s.moveCount);
  const history = useCubeStore((s) => s.history);
  const redoLen = useCubeStore((s) => s.redoStack.length);
  const soundEnabled = useCubeStore((s) => s.soundEnabled);
  const cubeSkin = useCubeStore((s) => s.cubeSkin);
  const colorblindMode = useCubeStore((s) => s.colorblindMode);
  const showNetMap = useCubeStore((s) => s.showNetMap);
  const scrambleDepth = useCubeStore((s) => s.scrambleDepth);
  const isBusy = useCubeStore((s) => s.activeMove !== null || s.moveQueue.length > 0);
  const isAutoPlaying = useCubeStore((s) => s.isAutoPlaying);

  const scramble = useCubeStore((s) => s.scramble);
  const setScrambleDepth = useCubeStore((s) => s.setScrambleDepth);
  const resetCube = useCubeStore((s) => s.resetCube);
  const undo = useCubeStore((s) => s.undo);
  const redo = useCubeStore((s) => s.redo);
  const toggleSound = useCubeStore((s) => s.toggleSound);
  const setShowShortcutsModal = useCubeStore((s) => s.setShowShortcutsModal);
  const setCubeSkin = useCubeStore((s) => s.setCubeSkin);
  const toggleColorblindMode = useCubeStore((s) => s.toggleColorblindMode);
  const toggleNetMap = useCubeStore((s) => s.toggleNetMap);
  const mlLabOpen = useMlStore((s) => s.isOpen);
  const mlIsTraining = useMlStore(
    (s) => s.progress.status === 'training' || s.progress.status === 'initializing'
  );
  const toggleMlLab = useMlStore((s) => s.toggleLab);

  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (historyRef.current && !historyRef.current.contains(e.target as Node)) {
        setHistoryOpen(false);
      }
      if (themeRef.current && !themeRef.current.contains(e.target as Node)) {
        setThemeOpen(false);
      }
      if (scrambleRef.current && !scrambleRef.current.contains(e.target as Node)) {
        setScrambleMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    return () => document.removeEventListener('mousedown', onPointerDown);
  }, []);

  const handleShare = async () => {
    const url = buildFullShareUrl({
      state: cubeState,
      skin: cubeSkin,
      colorblind: colorblindMode,
    });
    try {
      window.history.replaceState(null, '', url);
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(url);
      }
    } catch {
      // Clipboard may be restricted in headless contexts; URL hash is still updated
    }
    setCopiedShare(true);
    setTimeout(() => setCopiedShare(false), 2000);
  };

  return (
    <header className="pointer-events-none fixed top-0 inset-x-0 z-40 flex items-center justify-between px-5 py-4">
      {/* Left: Brand, Status & Interactive Move History Popover */}
      <div className="pointer-events-auto relative" ref={historyRef}>
        <div className="flex items-center gap-3 rounded-2xl border border-white/10 bg-zinc-950/70 px-4 py-2.5 backdrop-blur-xl shadow-2xl shadow-black/40">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/25">
            <Box className="h-4.5 w-4.5 text-white" strokeWidth={2.2} />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-white">Cubex</h1>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                  isSolved
                    ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                    : 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30'
                }`}
              >
                {isSolved && <CheckCircle2 className="h-3 w-3" />}
                {isSolved ? 'Solved' : 'Unsolved'}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setHistoryOpen((o) => !o)}
              className="mt-0.5 inline-flex items-center gap-1.5 text-[11px] text-zinc-400 transition hover:text-zinc-100 cursor-pointer"
              title="Inspect recorded move history"
            >
              <History className="h-3 w-3 text-indigo-400" />
              Moves: <span className="font-mono text-zinc-200">{moveCount}</span>
              <span className="text-[10px] text-indigo-300/80 underline-offset-2 hover:underline">
                History
              </span>
            </button>
          </div>
        </div>

        {historyOpen && (
          <div className="absolute left-0 top-full mt-2 w-[340px] max-w-[calc(100vw-2.5rem)] rounded-2xl border border-white/12 bg-zinc-950/95 p-3.5 shadow-2xl shadow-black/70 backdrop-blur-xl">
            <div className="mb-2.5 flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <History className="h-3.5 w-3.5 text-indigo-400" />
                <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
                  Move History ({history.length})
                </span>
              </div>
              <button
                type="button"
                onClick={() => setHistoryOpen(false)}
                className="rounded-lg p-1 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            {history.length === 0 ? (
              <p className="py-3 text-center text-[11px] text-zinc-500">
                No moves recorded yet. Turn any face or play a solve to build history.
              </p>
            ) : (
              <div className="max-h-48 overflow-y-auto pr-1">
                <div className="flex flex-wrap gap-1">
                  {history.map((m, idx) => (
                    <span
                      key={`${idx}-${m}`}
                      className="inline-flex items-center gap-1 rounded-md bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-zinc-200 ring-1 ring-white/5"
                    >
                      <span className="text-[9px] text-zinc-500">{idx + 1}.</span>
                      {m}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: Primary Actions, 2D Net, Skins/Accessibility, Share, & Keys */}
      <div className="pointer-events-auto flex items-center gap-1 rounded-2xl border border-white/10 bg-zinc-950/70 p-1.5 backdrop-blur-xl shadow-2xl shadow-black/40">
        {/* Split Scramble Button + Depth Selector Dropdown */}
        <div className="relative" ref={scrambleRef}>
          <div className="inline-flex h-8 items-stretch overflow-hidden rounded-xl bg-indigo-500/90 shadow-md shadow-indigo-500/20">
            <button
              type="button"
              onClick={() => scramble(scrambleDepth)}
              className="inline-flex items-center gap-1.5 pl-3.5 pr-2.5 text-xs font-semibold text-white transition hover:bg-indigo-400 active:brightness-95 cursor-pointer"
              title={`Scramble from solved with ${scrambleDepth} move${scrambleDepth === 1 ? '' : 's'}`}
            >
              <Shuffle className="h-3.5 w-3.5" />
              <span>Scramble</span>
              <span className="rounded bg-black/25 px-1.5 py-0.5 font-mono text-[10px] leading-none text-indigo-100">
                {scrambleDepth}
              </span>
            </button>
            <button
              type="button"
              aria-label="Choose scramble depth"
              aria-haspopup="menu"
              aria-expanded={scrambleMenuOpen}
              onClick={() => setScrambleMenuOpen((o) => !o)}
              className="inline-flex items-center justify-center border-l border-white/20 px-2 text-white transition hover:bg-indigo-400 active:brightness-95 cursor-pointer"
              title="Set scramble depth (1–40 moves)"
            >
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform duration-150 ${
                  scrambleMenuOpen ? 'rotate-180' : ''
                }`}
              />
            </button>
          </div>

          {scrambleMenuOpen && (
            <div
              role="menu"
              aria-label="Scramble depth selector"
              className="absolute left-0 top-full mt-2 w-[240px] rounded-2xl border border-white/12 bg-zinc-950/95 p-3 shadow-2xl shadow-black/70 backdrop-blur-xl space-y-2.5"
            >
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
                  Scramble Depth
                </span>
                <span className="font-mono text-[10px] text-indigo-300">
                  {scrambleDepth} {scrambleDepth === 1 ? 'move' : 'moves'}
                </span>
              </div>

              <div className="grid grid-cols-5 gap-1">
                {SCRAMBLE_DEPTH_PRESETS.map((d) => {
                  const selected = d === scrambleDepth;
                  return (
                    <button
                      key={d}
                      type="button"
                      onClick={() => {
                        setScrambleDepth(d);
                        scramble(d);
                        setScrambleMenuOpen(false);
                      }}
                      className={`rounded-lg py-1.5 font-mono text-xs font-semibold transition cursor-pointer ${
                        selected
                          ? 'bg-indigo-500 text-white shadow-sm shadow-indigo-500/30'
                          : 'bg-white/[0.06] text-zinc-300 hover:bg-white/15 hover:text-white'
                      }`}
                    >
                      {d}
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-1.5 border-t border-white/10 pt-2">
                <span className="text-[10px] text-zinc-400">Custom:</span>
                <input
                  type="number"
                  aria-label="Custom scramble depth"
                  min={1}
                  max={40}
                  value={scrambleDepth}
                  onChange={(e) => setScrambleDepth(Number(e.target.value) || 1)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      scramble(scrambleDepth);
                      setScrambleMenuOpen(false);
                    }
                  }}
                  className="w-14 rounded-lg border border-white/12 bg-zinc-900 px-2 py-1 font-mono text-xs text-zinc-100 outline-none focus:border-indigo-400/60"
                />
                <button
                  type="button"
                  onClick={() => {
                    scramble(scrambleDepth);
                    setScrambleMenuOpen(false);
                  }}
                  className="flex-1 rounded-lg bg-indigo-500/85 px-2 py-1 text-[11px] font-semibold text-white transition hover:bg-indigo-400 cursor-pointer"
                >
                  Apply
                </button>
              </div>
              <p className="text-[10px] leading-snug text-zinc-500">
                Resets from solved so depth is exact — ideal for testing ML models!
              </p>
            </div>
          )}
        </div>

        <div className="mx-1 h-5 w-px bg-white/10" />

        <button
          onClick={undo}
          disabled={history.length === 0 || (!isAutoPlaying && isBusy)}
          className="rounded-xl p-2 text-zinc-300 transition hover:bg-white/10 hover:text-white disabled:opacity-35 disabled:hover:bg-transparent cursor-pointer disabled:cursor-not-allowed"
          title="Undo (⌘Z)"
        >
          <Undo2 className="h-4 w-4" />
        </button>

        <button
          onClick={redo}
          disabled={redoLen === 0 || isBusy}
          className="rounded-xl p-2 text-zinc-300 transition hover:bg-white/10 hover:text-white disabled:opacity-35 disabled:hover:bg-transparent cursor-pointer disabled:cursor-not-allowed"
          title="Redo (⇧⌘Z)"
        >
          <Redo2 className="h-4 w-4" />
        </button>

        <button
          onClick={resetCube}
          className="rounded-xl p-2 text-zinc-300 transition hover:bg-white/10 hover:text-white cursor-pointer"
          title="Reset to solved cube"
        >
          <RotateCcw className="h-4 w-4" />
        </button>

        <div className="mx-1 h-5 w-px bg-white/10" />

        {/* Modular ML & RL Training Lab */}
        <button
          type="button"
          onClick={toggleMlLab}
          className={`relative inline-flex items-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-semibold transition cursor-pointer ${
            mlLabOpen
              ? 'bg-gradient-to-r from-cyan-500/30 to-indigo-500/30 text-cyan-200 ring-1 ring-cyan-400/50'
              : 'text-zinc-200 hover:bg-white/10 hover:text-white'
          }`}
          title="Open ML & RL Training Lab (train Neural Networks & Trees in-browser)"
        >
          <BrainCircuit className="h-4 w-4 text-cyan-300" />
          <span className="hidden sm:inline">ML Lab</span>
          {mlIsTraining && (
            <span className="absolute -right-0.5 -top-0.5 flex h-2.5 w-2.5">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-cyan-400 opacity-75" />
              <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-cyan-400" />
            </span>
          )}
        </button>

        {/* Toggle 2D Unfolded Net Mini-Map */}
        <button
          onClick={toggleNetMap}
          className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-medium transition cursor-pointer ${
            showNetMap
              ? 'bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-400/40'
              : 'text-zinc-300 hover:bg-white/10 hover:text-white'
          }`}
          title="Toggle 2D unfolded cube net mini-map"
        >
          <Grid2x2 className="h-4 w-4" />
          <span className="hidden lg:inline">2D Net</span>
        </button>

        {/* Cube Skins & Colorblind Accessibility Popover */}
        <div className="relative" ref={themeRef}>
          <button
            type="button"
            onClick={() => setThemeOpen((o) => !o)}
            className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-medium transition cursor-pointer ${
              themeOpen || colorblindMode || cubeSkin !== 'obsidian'
                ? 'bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-400/40'
                : 'text-zinc-300 hover:bg-white/10 hover:text-white'
            }`}
            title="Cube skins & colorblind accessibility"
          >
            <Palette className="h-4 w-4" />
            <span className="hidden lg:inline">Style</span>
          </button>

          {themeOpen && (
            <div className="absolute right-0 top-full mt-2 w-[280px] rounded-2xl border border-white/12 bg-zinc-950/95 p-3.5 shadow-2xl shadow-black/70 backdrop-blur-xl space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
                  Cube Skin
                </span>
                <button
                  type="button"
                  onClick={() => setThemeOpen(false)}
                  className="rounded-lg p-1 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="space-y-1.5">
                {CUBE_SKINS.map((s) => {
                  const selected = s.id === cubeSkin;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setCubeSkin(s.id)}
                      className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left transition cursor-pointer ${
                        selected
                          ? 'border-indigo-400/50 bg-indigo-500/20 text-white'
                          : 'border-white/8 bg-white/[0.03] text-zinc-300 hover:bg-white/[0.08]'
                      }`}
                    >
                      <div>
                        <div className="text-xs font-semibold">{s.name}</div>
                        <div className="text-[10px] text-zinc-400">{s.description}</div>
                      </div>
                      <span
                        className="h-5 w-5 shrink-0 rounded-md ring-1 ring-white/25"
                        style={{ backgroundColor: s.bodyColor }}
                      />
                    </button>
                  );
                })}
              </div>

              <div className="border-t border-white/10 pt-3">
                <button
                  type="button"
                  role="switch"
                  aria-checked={colorblindMode}
                  onClick={toggleColorblindMode}
                  className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2.5 text-left transition cursor-pointer ${
                    colorblindMode
                      ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-100'
                      : 'border-white/8 bg-white/[0.03] text-zinc-300 hover:bg-white/[0.08]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-xs font-semibold">
                      <Accessibility className="h-3.5 w-3.5 text-emerald-300" />
                      Colorblind Assist
                    </div>
                    <p className="mt-0.5 text-[10px] text-zinc-400">
                      Okabe-Ito palette + tile symbols ({Object.values(TILE_SYMBOLS).map((t) => t.symbol).join(' ')})
                    </p>
                  </div>
                  <span
                    className={`flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 transition ${
                      colorblindMode ? 'bg-emerald-500 justify-end' : 'bg-white/15 justify-start'
                    }`}
                  >
                    <span className="h-4 w-4 rounded-full bg-white shadow" />
                  </span>
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Shareable Static URL */}
        <button
          onClick={handleShare}
          className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-medium transition cursor-pointer ${
            copiedShare
              ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/40'
              : 'text-zinc-300 hover:bg-white/10 hover:text-white'
          }`}
          title="Copy shareable static URL for current cube state & style"
        >
          {copiedShare ? <Check className="h-4 w-4" /> : <Share2 className="h-4 w-4" />}
          <span className="hidden md:inline">{copiedShare ? 'Copied!' : 'Share'}</span>
        </button>

        <div className="mx-1 h-5 w-px bg-white/10" />

        <button
          onClick={toggleSound}
          className="rounded-xl p-2 text-zinc-300 transition hover:bg-white/10 hover:text-white cursor-pointer"
          title={soundEnabled ? 'Mute sound effects' : 'Enable sound effects'}
        >
          {soundEnabled ? <Volume2 className="h-4 w-4" /> : <VolumeX className="h-4 w-4 text-zinc-500" />}
        </button>

        <button
          onClick={() => setShowShortcutsModal(true)}
          className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-2 text-xs font-medium text-zinc-300 transition hover:bg-white/10 hover:text-white cursor-pointer"
          title="Keyboard shortcuts (?)"
        >
          <Keyboard className="h-4 w-4" />
          <span className="hidden sm:inline">Keys</span>
        </button>
      </div>
    </header>
  );
};
