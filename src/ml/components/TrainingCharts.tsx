import React, { useState } from 'react';
import {
  CalibrationPoint,
  DepthEvalResult,
  FeatureImportanceItem,
  TrainingMetricPoint,
} from '../types';
import { LossWindowMode, selectLossWindow } from './lossChartUtils';

interface TrainingChartsProps {
  history: TrainingMetricPoint[];
  evalByDepth: DepthEvalResult[];
  calibration: CalibrationPoint[];
  featureImportances: FeatureImportanceItem[];
}

export const TrainingCharts: React.FC<TrainingChartsProps> = ({
  history,
  evalByDepth,
  calibration,
  featureImportances,
}) => {
  const [logScale, setLogScale] = useState(false);
  const [windowMode, setWindowMode] = useState<LossWindowMode>('current-depth');

  const hasRewards = history.some((h) => h.avgReward !== undefined);
  const lossWindow = selectLossWindow(history, windowMode);
  const visibleHistory = lossWindow.points;

  // Build SVG path for Loss curve
  const renderLineChart = (
    values: { x: number; y: number }[],
    stroke: string,
    useLog: boolean
  ) => {
    const W = 440;
    const H = 118;
    const padL = 38;
    const padR = 10;
    const padT = 10;
    const padB = 20;

    if (values.length === 0) {
      return (
        <div className="flex h-[118px] items-center justify-center text-[11px] text-zinc-500">
          Waiting for training steps…
        </div>
      );
    }

    const mapped = values.map((p) => ({
      x: p.x,
      y: useLog ? Math.log10(Math.max(1e-4, p.y)) : p.y,
    }));

    const minX = mapped[0].x;
    const maxX = Math.max(minX + 1, mapped[mapped.length - 1].x);
    let minY = Math.min(...mapped.map((p) => p.y));
    let maxY = Math.max(...mapped.map((p) => p.y));
    if (Math.abs(maxY - minY) < 1e-5) {
      minY -= 0.5;
      maxY += 0.5;
    }

    const sx = (x: number) => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
    const sy = (y: number) => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);

    const pathD = mapped
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`)
      .join(' ');

    const areaD = `${pathD} L ${sx(mapped[mapped.length - 1].x).toFixed(1)} ${(H - padB).toFixed(1)} L ${sx(mapped[0].x).toFixed(1)} ${(H - padB).toFixed(1)} Z`;

    const fmt = (v: number) => (useLog ? Math.pow(10, v).toFixed(2) : v.toFixed(2));

    return (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-[118px] overflow-visible">
        {/* Horizontal gridlines */}
        {[0, 0.5, 1].map((frac) => {
          const yVal = minY + frac * (maxY - minY);
          const py = sy(yVal);
          return (
            <g key={frac}>
              <line
                x1={padL}
                y1={py}
                x2={W - padR}
                y2={py}
                stroke="rgba(255,255,255,0.07)"
                strokeDasharray="3 3"
              />
              <text
                x={padL - 5}
                y={py + 3}
                textAnchor="end"
                className="fill-zinc-500 font-mono text-[9px]"
              >
                {fmt(yVal)}
              </text>
            </g>
          );
        })}

        <path d={areaD} fill={stroke} fillOpacity={0.12} />
        <path d={pathD} fill="none" stroke={stroke} strokeWidth={2} strokeLinejoin="round" />

        {/* X axis start & end step labels */}
        <text x={padL} y={H - 4} className="fill-zinc-500 font-mono text-[9px]">
          Step {minX}
        </text>
        <text x={W - padR} y={H - 4} textAnchor="end" className="fill-zinc-500 font-mono text-[9px]">
          Step {maxX}
        </text>
      </svg>
    );
  };

  const latestLoss =
    visibleHistory.length > 0 ? visibleHistory[visibleHistory.length - 1].loss : null;
  const minLoss =
    visibleHistory.length > 0 ? Math.min(...visibleHistory.map((h) => h.loss)) : null;

  return (
    <div className="space-y-3">
      {/* 1. Loss Over Time */}
      <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
              Training Loss
            </span>
            {latestLoss !== null && (
              <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[10px] text-indigo-200 truncate">
                now: {latestLoss.toFixed(3)} · min: {minLoss!.toFixed(3)}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() =>
                setWindowMode((m) => (m === 'current-depth' ? 'full' : 'current-depth'))
              }
              title={
                windowMode === 'current-depth'
                  ? 'Showing loss since last curriculum depth increase — click to zoom out to full run'
                  : 'Showing full run history — click to zoom into current curriculum depth'
              }
              className={`rounded-md px-1.5 py-0.5 text-[10px] font-mono transition cursor-pointer ${
                windowMode === 'current-depth'
                  ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/40'
                  : 'bg-white/5 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {windowMode === 'current-depth' && lossWindow.windowDepth !== null
                ? `d≤${lossWindow.windowDepth}`
                : 'Full'}
            </button>
            <button
              type="button"
              onClick={() => setLogScale((v) => !v)}
              className={`rounded-md px-1.5 py-0.5 text-[10px] font-mono transition cursor-pointer ${
                logScale
                  ? 'bg-indigo-500/30 text-indigo-200 ring-1 ring-indigo-400/40'
                  : 'bg-white/5 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Log
            </button>
          </div>
        </div>
        {renderLineChart(
          visibleHistory.map((h) => ({ x: h.step, y: h.loss })),
          '#818cf8',
          logScale
        )}
      </div>

      {/* 2. Solve Rate by Scramble Depth */}
      <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
            Held-Out Solve Rate by Depth
          </span>
          <span className="text-[10px] text-zinc-500">Beam / A* Eval</span>
        </div>

        {evalByDepth.length === 0 ? (
          <p className="py-4 text-center text-[11px] text-zinc-500">
            Evaluation runs automatically every eval interval…
          </p>
        ) : (
          <div
            className={`grid pt-1 ${
              evalByDepth.length > 14
                ? 'grid-cols-10 gap-1'
                : evalByDepth.length > 10
                  ? 'grid-cols-7 gap-1.5'
                  : evalByDepth.length > 6
                    ? 'grid-cols-5 gap-2'
                    : 'grid-cols-6 gap-2'
            }`}
          >
            {evalByDepth.map((d) => {
              const pct = Math.round(d.solveRate * 100);
              const compact = evalByDepth.length > 10;
              return (
                <div key={d.depth} className="flex flex-col items-center gap-1">
                  <span
                    className={`font-mono font-semibold text-zinc-200 ${
                      compact ? 'text-[9px]' : 'text-[10px]'
                    }`}
                  >
                    {pct}%
                  </span>
                  <div
                    className={`flex w-full items-end overflow-hidden rounded-md bg-white/[0.06] p-0.5 ${
                      compact ? 'h-11' : 'h-16'
                    }`}
                  >
                    <div
                      className={`w-full rounded-sm transition-all duration-300 ${
                        pct >= 80
                          ? 'bg-emerald-400'
                          : pct >= 40
                            ? 'bg-indigo-400'
                            : 'bg-amber-400/80'
                      }`}
                      style={{ height: `${Math.max(4, pct)}%` }}
                    />
                  </div>
                  <span className={`font-mono text-zinc-400 ${compact ? 'text-[9px]' : 'text-[10px]'}`}>
                    d={d.depth}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 3. Average Reward Curve (for DQN / ADI runs) */}
      {hasRewards && (
        <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
              Mean Step Reward
            </span>
            <span className="font-mono text-[10px] text-emerald-300">
              {history[history.length - 1]?.avgReward?.toFixed(3)}
            </span>
          </div>
          {renderLineChart(
            history
              .filter((h) => h.avgReward !== undefined)
              .map((h) => ({ x: h.step, y: h.avgReward! })),
            '#34d399',
            false
          )}
        </div>
      )}

      {/* 4. Heuristic Calibration Scatter (Predicted Distance vs True Scramble Depth) */}
      {calibration.length > 0 && (
        <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
              Value Heuristic Calibration
            </span>
            <span className="text-[10px] text-zinc-500">Predicted h(s) vs True Depth</span>
          </div>
          <svg viewBox="0 0 440 110" className="w-full h-[110px]">
            {(() => {
              const maxD = Math.max(
                4,
                ...calibration.map((c) => Math.max(c.trueDepth, c.predictedDistance))
              );
              const padL = 32;
              const padR = 12;
              const padT = 10;
              const padB = 20;
              const sx = (v: number) => padL + (v / maxD) * (440 - padL - padR);
              const sy = (v: number) => 110 - padB - (v / maxD) * (110 - padT - padB);
              return (
                <>
                  {/* Ideal y = x diagonal */}
                  <line
                    x1={sx(0)}
                    y1={sy(0)}
                    x2={sx(maxD)}
                    y2={sy(maxD)}
                    stroke="rgba(52,211,153,0.45)"
                    strokeDasharray="4 4"
                  />
                  {calibration.map((pt, i) => (
                    <circle
                      key={i}
                      cx={sx(pt.trueDepth)}
                      cy={sy(Math.min(maxD, pt.predictedDistance))}
                      r={3.2}
                      fill="#38bdf8"
                      fillOpacity={0.75}
                    />
                  ))}
                  <text x={padL} y={106} className="fill-zinc-500 font-mono text-[9px]">
                    True d=0
                  </text>
                  <text x={428} y={106} textAnchor="end" className="fill-zinc-500 font-mono text-[9px]">
                    True d={Math.ceil(maxD)}
                  </text>
                </>
              );
            })()}
          </svg>
        </div>
      )}

      {/* 5. Top Feature Importances (Random Forest, ExtraTrees, GBDT, Linear) */}
      {featureImportances.length > 0 && (
        <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
              Top Feature Importances
            </span>
            <span className="text-[10px] text-zinc-500">Split / Weight Gain</span>
          </div>
          <div className="space-y-1.5">
            {featureImportances.slice(0, 8).map((item) => {
              const maxImp = featureImportances[0]?.importance || 1;
              const barPct = Math.max(4, Math.round((item.importance / maxImp) * 100));
              return (
                <div key={item.featureIndex} className="space-y-0.5">
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="truncate text-zinc-300">{item.name}</span>
                    <span className="font-mono text-zinc-400">
                      {(item.importance * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400"
                      style={{ width: `${barPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
