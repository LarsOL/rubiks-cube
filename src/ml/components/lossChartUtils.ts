import { TrainingMetricPoint } from '../types';

export type LossWindowMode = 'current-depth' | 'full';

export interface LossWindowSelection {
  points: TrainingMetricPoint[];
  windowDepth: number | null;
  startStep: number | null;
}

/**
 * Selects either the full loss history or a sliding window starting at the most recent
 * curriculum depth increase so early high-loss warmup points don't flatten the active curve.
 */
export function selectLossWindow(
  history: TrainingMetricPoint[],
  mode: LossWindowMode
): LossWindowSelection {
  if (history.length === 0) {
    return { points: [], windowDepth: null, startStep: null };
  }

  const latestDepth = history[history.length - 1].curriculumDepth;
  if (mode === 'full') {
    return {
      points: history,
      windowDepth: latestDepth,
      startStep: history[0].step,
    };
  }

  let startIdx = 0;
  for (let i = history.length - 1; i > 0; i--) {
    if (history[i].curriculumDepth > history[i - 1].curriculumDepth) {
      startIdx = i;
      break;
    }
  }

  const points = history.slice(startIdx);
  return {
    points,
    windowDepth: latestDepth,
    startStep: points[0].step,
  };
}

/**
 * Formats estimated remaining training time from remaining steps and active steps/sec.
 */
export function formatEta(remainingSteps: number, stepsPerSec: number): string {
  if (remainingSteps <= 0) return '0s';
  if (!Number.isFinite(stepsPerSec) || stepsPerSec <= 0) return '—';
  const totalSec = Math.max(1, Math.round(remainingSteps / stepsPerSec));
  if (totalSec < 60) return `${totalSec}s`;
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  if (mins < 60) return `${mins}m ${secs}s`;
  const hours = Math.floor(mins / 60);
  const remMins = mins % 60;
  return `${hours}h ${remMins}m`;
}
