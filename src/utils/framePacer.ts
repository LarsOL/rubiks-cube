const MAX_FPS = 120;
const MIN_FRAME_INTERVAL_MS = 1000 / MAX_FPS;

/**
 * Schedules a single on-demand R3F frame invalidation capped at <= 120 FPS.
 * Prevents micro-bursts above 120 Hz and avoids scheduling duplicate timers.
 */
export function createFramePacer(invalidate: () => void) {
  let lastRenderAt = 0;
  let rafId: number | null = null;
  let timerId: ReturnType<typeof setTimeout> | null = null;

  const fire = () => {
    rafId = null;
    timerId = null;
    lastRenderAt = performance.now();
    invalidate();
  };

  const request = () => {
    if (rafId !== null || timerId !== null) return;
    const now = performance.now();
    const remaining = MIN_FRAME_INTERVAL_MS - (now - lastRenderAt);
    if (remaining <= 1) {
      rafId = requestAnimationFrame(fire);
    } else {
      timerId = setTimeout(() => {
        timerId = null;
        rafId = requestAnimationFrame(fire);
      }, remaining);
    }
  };

  const cancel = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (timerId !== null) {
      clearTimeout(timerId);
      timerId = null;
    }
  };

  return { request, cancel };
}
