import { Check, Cpu, Download, Play, Trash2, Upload } from 'lucide-react';
import React, { useRef } from 'react';
import { useCubeStore } from '../../store/useCubeStore';
import { useMlStore } from '../useMlStore';

export const ModelManager: React.FC = () => {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const userModels = useMlStore((s) => s.userModels);
  const pretrainedModels = useMlStore((s) => s.pretrainedModels);
  const removeUserModel = useMlStore((s) => s.removeUserModel);
  const exportModel = useMlStore((s) => s.exportModel);
  const importModel = useMlStore((s) => s.importModel);
  const prepareContinueFromUserModel = useMlStore((s) => s.prepareContinueFromUserModel);
  const prepareContinueFromPretrained = useMlStore((s) => s.prepareContinueFromPretrained);
  const closeLab = useMlStore((s) => s.closeLab);

  const selectedSolverId = useCubeStore((s) => s.selectedSolverId);
  const setSelectedSolverId = useCubeStore((s) => s.setSelectedSolverId);

  const selectInSolver = (id: string) => {
    setSelectedSolverId(id);
    closeLab();
  };

  return (
    <div className="space-y-4">
      {/* Import / Export Header */}
      <div className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5">
        <div>
          <p className="text-xs font-semibold text-zinc-100">Model Persistence (IndexedDB)</p>
          <p className="text-[10px] text-zinc-400">
            Saved models persist locally across refreshes and plug directly into the Solver dropdown.
          </p>
        </div>
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-white/15 bg-white/8 px-2.5 py-1.5 text-[11px] font-semibold text-zinc-100 transition hover:bg-white/15 cursor-pointer"
        >
          <Upload className="h-3.5 w-3.5 text-indigo-300" />
          Import
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept=".bin,.cubex-model.bin"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void importModel(f);
            e.target.value = '';
          }}
        />
      </div>

      {/* User-Trained Models */}
      <div className="space-y-2">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
          My Trained Models ({userModels.length})
        </h3>

        {userModels.length === 0 ? (
          <div className="rounded-xl border border-dashed border-white/10 px-4 py-6 text-center text-[11px] text-zinc-500">
            No user-trained models saved yet. Train a model in the Setup/Train tabs and click Save to add it here and to the Solver dropdown!
          </div>
        ) : (
          <div className="space-y-2">
            {userModels.map((m) => {
              const isSelected = selectedSolverId === m.id;
              return (
                <div
                  key={m.id}
                  className="rounded-xl border border-white/10 bg-white/[0.03] p-3 space-y-2"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="truncate text-xs font-semibold text-white">{m.name}</span>
                        <span className="rounded-full bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[9px] text-indigo-200">
                          {m.modelFamily}
                        </span>
                      </div>
                      <p className="mt-0.5 text-[10px] text-zinc-400">
                        {m.paradigm.toUpperCase()} · {m.encoding} · {m.paramCount.toLocaleString()} params ·{' '}
                        {Math.max(1, Math.round(m.sizeBytes / 1024))} KB
                      </p>
                    </div>

                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() => void prepareContinueFromUserModel(m.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-cyan-400/30 bg-cyan-500/15 px-2 py-1 text-[10px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25 cursor-pointer"
                        title="Load these weights and continue training"
                      >
                        <Play className="h-3 w-3" />
                        Continue
                      </button>
                      <button
                        type="button"
                        onClick={() => selectInSolver(m.id)}
                        className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[10px] font-semibold transition cursor-pointer ${
                          isSelected
                            ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/40'
                            : 'bg-indigo-500/85 text-white hover:bg-indigo-400'
                        }`}
                      >
                        {isSelected && <Check className="h-3 w-3" />}
                        {isSelected ? 'Selected' : 'Use Solver'}
                      </button>
                      <button
                        type="button"
                        onClick={() => void exportModel(m.id)}
                        className="rounded-lg border border-white/10 bg-white/5 p-1.5 text-zinc-300 hover:bg-white/12 cursor-pointer"
                        title="Export .cubex-model.bin"
                      >
                        <Download className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => void removeUserModel(m.id)}
                        className="rounded-lg border border-white/10 bg-white/5 p-1.5 text-zinc-400 hover:bg-red-500/20 hover:text-red-300 cursor-pointer"
                        title="Delete model"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {m.evalByDepth.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {m.evalByDepth.map((d) => (
                        <span
                          key={d.depth}
                          className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[9px] text-zinc-300"
                        >
                          d{d.depth}: {Math.round(d.solveRate * 100)}%
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Embedded Pretrained Models */}
      <div className="space-y-2 border-t border-white/10 pt-3">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
          Embedded Pretrained Weights ({pretrainedModels.length})
        </h3>
        <div className="space-y-2">
          {pretrainedModels.map((p) => {
            const isSelected = selectedSolverId === p.id;
            return (
              <div
                key={p.id}
                className="flex items-center justify-between gap-3 rounded-xl border border-white/10 bg-white/[0.03] p-3"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <Cpu className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                    <span className="truncate text-xs font-semibold text-white">{p.name}</span>
                    <span className="rounded-full bg-cyan-500/15 px-1.5 py-0.5 text-[9px] font-medium text-cyan-200">
                      {p.badge}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[10px] text-zinc-400">{p.description}</p>
                  <p className="mt-0.5 font-mono text-[9px] text-zinc-500">
                    Static bundle: {p.sizeKB} KB (loaded on demand)
                  </p>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => void prepareContinueFromPretrained(p.id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-cyan-400/30 bg-cyan-500/15 px-2 py-1.5 text-[10px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25 cursor-pointer"
                    title="Load pretrained weights and continue training"
                  >
                    <Play className="h-3 w-3" />
                    Continue
                  </button>
                  <button
                    type="button"
                    onClick={() => selectInSolver(p.id)}
                    className={`shrink-0 rounded-lg px-2.5 py-1.5 text-[10px] font-semibold transition cursor-pointer ${
                      isSelected
                        ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/40'
                        : 'bg-white/10 text-zinc-100 hover:bg-indigo-500/80'
                    }`}
                  >
                    {isSelected ? 'Selected' : 'Use Solver'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
