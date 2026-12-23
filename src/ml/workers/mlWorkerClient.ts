import { FaceletArray } from '../../core/cubeEngine';
import {
  ModelArtifactMeta,
  SearchConfig,
  SearchResult,
  TrainingConfig,
  TrainingProgressSnapshot,
} from '../types';

type ProgressListener = (snapshot: TrainingProgressSnapshot) => void;
type CheckpointListener = (meta: ModelArtifactMeta, blob: ArrayBuffer, step: number) => void;

class MlWorkerClient {
  private worker: Worker | null = null;
  private reqId = 0;
  private pending = new Map<
    number,
    { resolve: (val: unknown) => void; reject: (err: Error) => void }
  >();
  private progressListeners = new Set<ProgressListener>();
  private checkpointListeners = new Set<CheckpointListener>();

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./ml.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (event: MessageEvent) => {
        const data = event.data;
        if (data.type === 'progress') {
          this.progressListeners.forEach((cb) => cb(data.snapshot));
          return;
        }
        if (data.type === 'checkpoint') {
          this.checkpointListeners.forEach((cb) => cb(data.meta, data.blob, data.step));
          return;
        }
        const entry = this.pending.get(data.id);
        if (!entry) return;
        this.pending.delete(data.id);
        if (data.ok) {
          entry.resolve(data);
        } else {
          entry.reject(new Error(data.error || 'ML worker error'));
        }
      };
      this.worker.onerror = (err) => {
        for (const [, p] of this.pending) {
          p.reject(new Error(err.message || 'ML worker crashed'));
        }
        this.pending.clear();
      };
    }
    return this.worker;
  }

  onProgress(listener: ProgressListener): () => void {
    this.progressListeners.add(listener);
    return () => this.progressListeners.delete(listener);
  }

  onCheckpoint(listener: CheckpointListener): () => void {
    this.checkpointListeners.add(listener);
    return () => this.checkpointListeners.delete(listener);
  }

  private call<T>(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    const worker = this.ensureWorker();
    const id = ++this.reqId;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      worker.postMessage({ id, ...payload }, transfer);
    });
  }

  async startTraining(
    config: TrainingConfig,
    resumeFrom?: { meta: ModelArtifactMeta; blob: ArrayBuffer }
  ): Promise<{
    meta: ModelArtifactMeta;
    blob: ArrayBuffer;
    progress: TrainingProgressSnapshot;
  }> {
    if (resumeFrom) {
      const copy = resumeFrom.blob.slice(0);
      return this.call(
        {
          type: 'start-training',
          config,
          resumeFrom: { meta: resumeFrom.meta, blob: copy },
        },
        [copy]
      );
    }
    return this.call({ type: 'start-training', config });
  }

  async pauseTraining(): Promise<void> {
    await this.call({ type: 'pause-training' });
  }

  async resumeTraining(): Promise<void> {
    await this.call({ type: 'resume-training' });
  }

  async stopTraining(): Promise<void> {
    await this.call({ type: 'stop-training' });
  }

  async solveWithActiveCheckpoint(
    facelets: FaceletArray,
    search: SearchConfig
  ): Promise<SearchResult> {
    const res = await this.call<{ result: SearchResult }>({
      type: 'solve-active',
      facelets: new Uint8Array(facelets),
      search,
    });
    return res.result;
  }

  async solveWithSavedModel(
    meta: ModelArtifactMeta,
    blob: ArrayBuffer,
    facelets: FaceletArray,
    search: SearchConfig
  ): Promise<SearchResult> {
    // Copy blob so IndexedDB/cached buffer remains reusable
    const copy = blob.slice(0);
    const res = await this.call<{ result: SearchResult }>(
      {
        type: 'solve-model',
        meta,
        blob: copy,
        facelets: new Uint8Array(facelets),
        search,
      },
      [copy]
    );
    return res.result;
  }
}

export const mlWorkerClient = new MlWorkerClient();
