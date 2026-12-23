import { describe, expect, it } from 'vitest';
import { TrainingMetricPoint } from '../types';
import { formatEta, selectLossWindow } from './lossChartUtils';

function pt(step: number, loss: number, curriculumDepth: number): TrainingMetricPoint {
  return { step, loss, curriculumDepth, stepsPerSec: 50, timestamp: step * 1000 };
}

describe('selectLossWindow', () => {
  it('defaults current-depth window to the last curriculum depth increase', () => {
    const history: TrainingMetricPoint[] = [
      pt(1, 3.89, 2),
      pt(100, 0.12, 2),
      pt(200, 0.25, 3),
      pt(500, 0.15, 3),
      pt(1000, 0.85, 13),
      pt(2000, 0.78, 13),
      pt(3000, 0.72, 13),
    ];

    const win = selectLossWindow(history, 'current-depth');
    expect(win.windowDepth).toBe(13);
    expect(win.startStep).toBe(1000);
    expect(win.points.map((p) => p.step)).toEqual([1000, 2000, 3000]);
  });

  it('returns the full history when zoomed out to full mode', () => {
    const history: TrainingMetricPoint[] = [
      pt(1, 3.89, 2),
      pt(1000, 0.85, 13),
      pt(3000, 0.72, 13),
    ];

    const full = selectLossWindow(history, 'full');
    expect(full.points.length).toBe(3);
    expect(full.startStep).toBe(1);
    expect(full.windowDepth).toBe(13);
  });

  it('handles constant depth and empty history gracefully', () => {
    expect(selectLossWindow([], 'current-depth')).toEqual({
      points: [],
      windowDepth: null,
      startStep: null,
    });

    const flat = [pt(1, 2.5, 4), pt(20, 1.2, 4), pt(40, 0.8, 4)];
    const res = selectLossWindow(flat, 'current-depth');
    expect(res.startStep).toBe(1);
    expect(res.points.length).toBe(3);
  });
});

describe('formatEta', () => {
  it('formats remaining seconds, minutes, and hours cleanly', () => {
    expect(formatEta(0, 50)).toBe('0s');
    expect(formatEta(100, 0)).toBe('—');
    expect(formatEta(450, 10)).toBe('45s');
    expect(formatEta(3000, 20)).toBe('2m 30s');
    expect(formatEta(180000, 50)).toBe('1h 0m');
  });
});
