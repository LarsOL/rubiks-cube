import Cube from 'cubejs';

let initialized = false;

interface WorkerRequest {
  id: number;
  type: 'warmup' | 'solve';
  facelets?: string;
}

interface WorkerResponse {
  id: number;
  ok: boolean;
  solution?: string;
  error?: string;
}

function ensureInit() {
  if (!initialized) {
    Cube.initSolver();
    initialized = true;
  }
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const { id, type, facelets } = event.data;
  try {
    ensureInit();
    if (type === 'warmup') {
      const msg: WorkerResponse = { id, ok: true };
      self.postMessage(msg);
      return;
    }

    if (type === 'solve' && facelets) {
      const cube = Cube.fromString(facelets);
      const solution = cube.solve();
      const msg: WorkerResponse = { id, ok: true, solution };
      self.postMessage(msg);
      return;
    }

    throw new Error('Invalid worker request');
  } catch (err) {
    const msg: WorkerResponse = {
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
};
