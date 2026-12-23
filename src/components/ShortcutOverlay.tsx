import { Keyboard, Mouse, X } from 'lucide-react';
import React from 'react';
import { useCubeStore } from '../store/useCubeStore';

export const ShortcutOverlay: React.FC = () => {
  const show = useCubeStore((s) => s.showShortcutsModal);
  const setShow = useCubeStore((s) => s.setShowShortcutsModal);
  const keymapMode = useCubeStore((s) => s.keymapMode);
  const setKeymapMode = useCubeStore((s) => s.setKeymapMode);

  return (
    <>
      {/* Subtle bottom-left control legend */}
      <div className="pointer-events-auto fixed bottom-5 left-5 z-20 hidden items-center gap-2.5 rounded-xl border border-white/10 bg-zinc-950/65 px-3.5 py-2 text-[11px] text-zinc-400 backdrop-blur-xl md:flex">
        <span className="inline-flex items-center gap-1.5">
          <Mouse className="h-3.5 w-3.5 text-indigo-400" />
          <strong className="font-medium text-zinc-200">Left-drag</strong> turn
        </span>
        <span className="text-white/15">•</span>
        <span>
          <strong className="font-medium text-zinc-200">Right-drag / Arrows</strong> 360° look
        </span>
        <span className="text-white/15">•</span>
        <span>
          <kbd className="rounded bg-white/10 px-1 py-0.5 font-mono text-[10px] text-zinc-200">V</kbd> flip
        </span>
        <span className="text-white/15">•</span>
        <span>
          <kbd className="rounded bg-white/10 px-1 py-0.5 font-mono text-[10px] text-zinc-200">
            {keymapMode === 'beginner' ? 'H' : 'T'}
          </kbd>{' '}
          hint
        </span>
        <span className="text-white/15">•</span>
        <button
          onClick={() => setShow(true)}
          className="inline-flex items-center gap-1 text-zinc-300 transition hover:text-white cursor-pointer"
        >
          <kbd className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-zinc-200">
            ?
          </kbd>
          Keys
        </button>
      </div>

      {/* Modal */}
      {show && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Controls and Keybindings"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm"
          onClick={() => setShow(false)}
        >
          <div
            className="w-full max-w-xl rounded-2xl border border-white/12 bg-zinc-950/95 p-6 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-500/20 text-indigo-300">
                  <Keyboard className="h-4 w-4" />
                </div>
                <div>
                  <h2 className="text-sm font-semibold text-white">Controls & Keybindings</h2>
                  <p className="text-xs text-zinc-400">
                    All face turns automatically adapt to your current 360° camera view (even upside down!)
                  </p>
                </div>
              </div>
              <button
                onClick={() => setShow(false)}
                className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-white/10 hover:text-white cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Keybinding Mode Switcher */}
            <div className="mb-4 grid grid-cols-2 gap-2 rounded-xl border border-white/10 bg-white/[0.03] p-1">
              <button
                onClick={() => setKeymapMode('beginner')}
                className={`rounded-lg px-3 py-2 text-left transition cursor-pointer ${
                  keymapMode === 'beginner'
                    ? 'bg-indigo-500/25 text-white ring-1 ring-indigo-400/50'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <div className="text-xs font-semibold">Beginner Visual (Default)</div>
                <div className="text-[10px] text-zinc-400">
                  View-relative U D L R F B + Shift for reverse
                </div>
              </button>
              <button
                onClick={() => setKeymapMode('ergonomic')}
                className={`rounded-lg px-3 py-2 text-left transition cursor-pointer ${
                  keymapMode === 'ergonomic'
                    ? 'bg-indigo-500/25 text-white ring-1 ring-indigo-400/50'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <div className="text-xs font-semibold">Two-Hand Ergonomic</div>
                <div className="text-[10px] text-zinc-400">
                  Home-row finger flicks (I J K F = R U R&apos; U&apos;, no Shift)
                </div>
              </button>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              {/* View-relative face turns */}
              <div className="space-y-2 rounded-xl border border-white/8 bg-white/[0.03] p-3.5">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                  {keymapMode === 'beginner'
                    ? 'Face Turns (View-Relative)'
                    : 'Home-Row Turns (View-Relative)'}
                </h3>
                <div className="space-y-1.5 text-xs">
                  {(keymapMode === 'beginner'
                    ? [
                        ['U / D', 'Top / Bottom face'],
                        ['L / R', 'Left / Right face'],
                        ['F / B', 'Front / Back face'],
                        ['M / E / S', 'Middle slices'],
                        ['Shift + Key', 'Counter-clockwise (′)'],
                      ]
                    : [
                        ['I / K', 'Right up / down (R / R′)'],
                        ['J / F', 'Top left / right (U / U′)'],
                        ['D / E', 'Left down / up (L / L′)'],
                        ['H / G', 'Front CW / CCW (F / F′)'],
                        ['S / L', 'Bottom CW / CCW (D / D′)'],
                        ['O / W', 'Back CW / CCW (B / B′)'],
                      ]
                  ).map(([k, desc]) => (
                    <div key={k} className="flex items-center justify-between gap-2">
                      <span className="text-zinc-300">{desc}</span>
                      <kbd className="shrink-0 rounded bg-white/10 px-1.5 py-0.5 font-mono text-[11px] text-zinc-100">
                        {k}
                      </kbd>
                    </div>
                  ))}
                </div>
              </div>

              {/* 360° Look Around, Hints & Solver */}
              <div className="space-y-2 rounded-xl border border-white/8 bg-white/[0.03] p-3.5">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
                  360° Look Around & Hints
                </h3>
                <div className="space-y-1.5 text-xs">
                  {[
                    ['↑ ↓ ← →', 'Orbit cube 45° (full 360°)'],
                    ['Shift + ←/→', 'Roll camera ±45°'],
                    ['V', 'Flip cube 180° upside down'],
                    ['0 / 1–8', 'Quick camera presets'],
                    [keymapMode === 'beginner' ? 'H / T' : 'T', 'Hint → Reveal → Do Move'],
                    ['Space / [ ]', 'Play / Step full solution'],
                    ['⌘Z / ⇧⌘Z', 'Undo / Redo'],
                  ].map(([k, desc]) => (
                    <div key={k} className="flex items-center justify-between gap-2">
                      <span className="text-zinc-300">{desc}</span>
                      <kbd className="shrink-0 rounded bg-white/10 px-1.5 py-0.5 font-mono text-[11px] text-zinc-100">
                        {k}
                      </kbd>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
