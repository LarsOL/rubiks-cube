import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createFramePacer } from './framePacer';

describe('framePacer (zero-idle & <= 120 FPS guardrails)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    let rafHandle = 0;
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      const id = ++rafHandle;
      setTimeout(() => cb(performance.now()), 4); // simulate fast 250Hz display
      return id;
    });
    vi.stubGlobal('cancelAnimationFrame', (id: number) => {
      clearTimeout(id);
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('triggers zero renders when idle (no requests)', () => {
    const invalidate = vi.fn();
    const pacer = createFramePacer(invalidate);

    vi.advanceTimersByTime(3000);
    expect(invalidate).not.toHaveBeenCalled();

    pacer.cancel();
  });

  it('coalesces rapid burst requests into a single frame invalidation', () => {
    const invalidate = vi.fn();
    const pacer = createFramePacer(invalidate);

    for (let i = 0; i < 50; i++) {
      pacer.request();
    }

    vi.advanceTimersByTime(16);
    expect(invalidate).toHaveBeenCalledTimes(1);

    pacer.cancel();
  });

  it('caps continuous render requests strictly at <= 120 FPS even on a 250Hz RAF clock', () => {
    const invalidate = vi.fn();
    const pacer = createFramePacer(() => {
      invalidate();
      pacer.request(); // simulate continuous animation loop
    });

    pacer.request();
    vi.advanceTimersByTime(1000);
    pacer.cancel();

    // Must never exceed 120 FPS (allow tiny timer boundary slack <= 122)
    expect(invalidate.mock.calls.length).toBeGreaterThan(60);
    expect(invalidate.mock.calls.length).toBeLessThanOrEqual(122);
  });

  it('cancels pending frame requests cleanly without firing after cancel', () => {
    const invalidate = vi.fn();
    const pacer = createFramePacer(invalidate);

    pacer.request();
    pacer.cancel();
    vi.advanceTimersByTime(100);

    expect(invalidate).not.toHaveBeenCalled();
  });
});
