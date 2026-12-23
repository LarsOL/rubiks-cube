export interface PerfSnapshotLike {
  framesRendered: number;
  avgFps: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  dpr: number;
}

export interface BenchmarkReportLike {
  idle?: PerfSnapshotLike;
  active?: PerfSnapshotLike;
}

/**
 * Shared performance budgets enforced by both automated tests and live `?bench=1`.
 * Thresholds catch serious regressions (e.g. idle spin loops, geometry explosion,
 * unshared materials, or O(n²) solver slowdowns) without flaking across machines.
 */
export const RENDER_BUDGETS = {
  maxIdleFrames: 0,
  maxTriangles: 12_000,
  maxDrawCalls: 95,
  maxGeometries: 12,
  maxDpr: 1.5,
  maxActiveAvgFps: 125,
} as const;

export const COMPUTE_BUDGETS_MS = {
  moves10k: 300,
  faceletMoves200k: 180,
  mlFeatureEncode10k: 250,
  faceletAndShare1k: 250,
  viewMapping10k: 80,
  beginner20Solves: 450,
  cfop20Solves: 900,
  kociemba10SolvesPostWarmup: 1200,
  drills50Generations: 250,
  storeE2eHappyPaths: 250,
} as const;

export interface BudgetEvaluation {
  passed: boolean;
  violations: string[];
}

export function evaluateLiveBenchmark(report: BenchmarkReportLike): BudgetEvaluation {
  const violations: string[] = [];

  if (report.idle) {
    if (report.idle.framesRendered > RENDER_BUDGETS.maxIdleFrames) {
      violations.push(
        `Idle frames rendered (${report.idle.framesRendered}) exceeded budget (${RENDER_BUDGETS.maxIdleFrames})`
      );
    }
    if (report.idle.triangles > RENDER_BUDGETS.maxTriangles) {
      violations.push(
        `Triangles/frame (${report.idle.triangles}) exceeded budget (${RENDER_BUDGETS.maxTriangles})`
      );
    }
    if (report.idle.drawCalls > RENDER_BUDGETS.maxDrawCalls) {
      violations.push(
        `Draw calls/frame (${report.idle.drawCalls}) exceeded budget (${RENDER_BUDGETS.maxDrawCalls})`
      );
    }
    if (report.idle.geometries > RENDER_BUDGETS.maxGeometries) {
      violations.push(
        `GPU geometries (${report.idle.geometries}) exceeded budget (${RENDER_BUDGETS.maxGeometries})`
      );
    }
    if (report.idle.dpr > RENDER_BUDGETS.maxDpr) {
      violations.push(`DPR (${report.idle.dpr}) exceeded budget (${RENDER_BUDGETS.maxDpr})`);
    }
  }

  if (report.active) {
    if (report.active.avgFps > RENDER_BUDGETS.maxActiveAvgFps) {
      violations.push(
        `Active avg FPS (${report.active.avgFps}) exceeded 120 FPS cap (${RENDER_BUDGETS.maxActiveAvgFps})`
      );
    }
    if (report.active.triangles > RENDER_BUDGETS.maxTriangles) {
      violations.push(
        `Active triangles/frame (${report.active.triangles}) exceeded budget (${RENDER_BUDGETS.maxTriangles})`
      );
    }
  }

  return {
    passed: violations.length === 0,
    violations,
  };
}
