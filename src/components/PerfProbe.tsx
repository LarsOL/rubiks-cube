import { useFrame, useThree } from '@react-three/fiber';
import React, { useEffect, useRef } from 'react';
import { BudgetEvaluation, evaluateLiveBenchmark } from '../perf/benchmarkBudget';
import { useCubeStore } from '../store/useCubeStore';
import { stripBenchQueryParam } from './perfProbeUtils';

export interface CubexPerfSnapshot {
  framesRendered: number;
  elapsedMs: number;
  avgFps: number;
  maxFps: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  programs: number;
  dpr: number;
}

export interface CubexBenchmarkReport {
  status: 'running-idle' | 'running-active' | 'done';
  idle?: CubexPerfSnapshot;
  active?: CubexPerfSnapshot;
  budget?: BudgetEvaluation;
}

declare global {
  interface Window {
    __CUBEX_PERF__?: {
      reset: () => void;
      snapshot: () => CubexPerfSnapshot;
    };
  }
}

export const PerfProbe: React.FC = () => {
  const { gl } = useThree();
  const stateRef = useRef({
    frames: 0,
    startTime: performance.now(),
    lastFrameTime: 0,
    minDeltaMs: Infinity,
  });

  useFrame(() => {
    const now = performance.now();
    const s = stateRef.current;
    s.frames += 1;
    if (s.lastFrameTime > 0) {
      const dt = now - s.lastFrameTime;
      if (dt > 0.5 && dt < s.minDeltaMs) {
        s.minDeltaMs = dt;
      }
    }
    s.lastFrameTime = now;
  });

  useEffect(() => {
    const reset = () => {
      stateRef.current = {
        frames: 0,
        startTime: performance.now(),
        lastFrameTime: 0,
        minDeltaMs: Infinity,
      };
    };

    const snapshot = (): CubexPerfSnapshot => {
      const s = stateRef.current;
      const elapsedMs = Math.max(1, performance.now() - s.startTime);
      const avgFps = Number(((s.frames / elapsedMs) * 1000).toFixed(1));
      const maxFps =
        s.minDeltaMs < Infinity ? Number((1000 / s.minDeltaMs).toFixed(1)) : 0;

      return {
        framesRendered: s.frames,
        elapsedMs: Math.round(elapsedMs),
        avgFps,
        maxFps,
        drawCalls: gl.info.render.calls,
        triangles: gl.info.render.triangles,
        geometries: gl.info.memory.geometries,
        textures: gl.info.memory.textures,
        programs: gl.info.programs?.length ?? 0,
        dpr: gl.getPixelRatio(),
      };
    };

    window.__CUBEX_PERF__ = { reset, snapshot };

    // Optional live benchmark runner activated only via ?bench=1
    const params = new URLSearchParams(window.location.search);
    if (params.get('bench') !== '1') {
      return () => {
        delete window.__CUBEX_PERF__;
      };
    }

    const panel = document.createElement('div');
    panel.setAttribute('data-testid', 'bench-panel');
    panel.style.cssText =
      'position:fixed;top:84px;right:20px;z-index:9999;width:340px;max-height:calc(100vh - 120px);display:flex;flex-direction:column;border-radius:14px;background:rgba(9,11,16,0.92);border:1px solid rgba(255,255,255,0.16);color:#e4e4e7;font:11px/1.45 JetBrains Mono,monospace;backdrop-filter:blur(12px);box-shadow:0 20px 40px rgba(0,0,0,0.55);overflow:hidden;';

    const header = document.createElement('div');
    header.style.cssText =
      'display:flex;align-items:center;justify-content:space-between;padding:8px 12px;border-bottom:1px solid rgba(255,255,255,0.1);background:rgba(255,255,255,0.03);font-family:system-ui,-apple-system,sans-serif;';

    const title = document.createElement('span');
    title.textContent = 'Live Benchmark (?bench=1)';
    title.style.cssText =
      'font-size:11px;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;color:#a5b4fc;';

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.setAttribute('aria-label', 'Close benchmark overlay');
    closeBtn.setAttribute('data-testid', 'bench-close');
    closeBtn.title = 'Close benchmark overlay (Esc)';
    closeBtn.textContent = '×';
    closeBtn.style.cssText =
      'width:22px;height:22px;display:inline-flex;align-items:center;justify-content:center;border:none;border-radius:6px;background:rgba(255,255,255,0.08);color:#e4e4e7;font-size:15px;line-height:1;cursor:pointer;transition:background 150ms ease,color 150ms ease;';
    closeBtn.addEventListener('mouseenter', () => {
      closeBtn.style.background = 'rgba(255,255,255,0.18)';
      closeBtn.style.color = '#ffffff';
    });
    closeBtn.addEventListener('mouseleave', () => {
      closeBtn.style.background = 'rgba(255,255,255,0.08)';
      closeBtn.style.color = '#e4e4e7';
    });

    header.appendChild(title);
    header.appendChild(closeBtn);

    const output = document.createElement('pre');
    output.setAttribute('data-testid', 'bench-output');
    output.style.cssText =
      'margin:0;padding:10px 14px 12px;overflow:auto;white-space:pre-wrap;font:11px/1.45 JetBrains Mono,monospace;';

    panel.appendChild(header);
    panel.appendChild(output);
    document.body.appendChild(panel);

    let cancelled = false;
    const closeOverlay = () => {
      if (cancelled) return;
      cancelled = true;
      panel.remove();
      window.removeEventListener('keydown', onKeyDown);
      try {
        window.history.replaceState(null, '', stripBenchQueryParam(window.location.href));
      } catch {
        // Non-fatal in restricted history environments
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        closeOverlay();
      }
    };

    closeBtn.addEventListener('click', closeOverlay);
    window.addEventListener('keydown', onKeyDown);

    const renderReport = (report: CubexBenchmarkReport) => {
      output.textContent = JSON.stringify(report, null, 2);
    };

    const run = async () => {
      renderReport({ status: 'running-idle' });
      // Wait 1.2s for startup settle
      await new Promise((r) => setTimeout(r, 1200));
      if (cancelled) return;

      // Phase 1: 3s completely idle
      reset();
      await new Promise((r) => setTimeout(r, 3000));
      if (cancelled) return;
      const idle = snapshot();

      // Phase 2: 2.2s active scramble animation
      renderReport({ status: 'running-active', idle });
      reset();
      useCubeStore.getState().scramble(20);
      await new Promise((r) => setTimeout(r, 2200));
      if (cancelled) return;
      const active = snapshot();
      const budget = evaluateLiveBenchmark({ idle, active });

      renderReport({ status: 'done', idle, active, budget });
    };

    run();

    return () => {
      cancelled = true;
      window.removeEventListener('keydown', onKeyDown);
      panel.remove();
      delete window.__CUBEX_PERF__;
    };
  }, [gl]);

  return null;
};
