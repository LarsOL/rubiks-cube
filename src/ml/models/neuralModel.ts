import type * as TfCore from '@tensorflow/tfjs-core';
import type * as TfLayers from '@tensorflow/tfjs-layers';
import { applyFaceletMoveByIndex, createSolvedFacelets, FaceletArray } from '../../core/cubeEngine';
import { encodeBatch, getFeatureDimension } from '../features';
import {
  BackendBenchmarkResult,
  ComputeBackend,
  FeatureEncoding,
  ModelArtifactMeta,
  ModelFamily,
  NeuralArchConfig,
  TrainingConfig,
} from '../types';
import { ModelOutputMode, TrainableModel, TrainBatchOptions } from './types';

// ============================================================================
// IEEE-754 Float16 Binary Packing (50% smaller NN weight files!)
// ============================================================================

const f32ViewBuf = new ArrayBuffer(4);
const f32View = new Float32Array(f32ViewBuf);
const u32View = new Uint32Array(f32ViewBuf);

function f32ToF16Single(val: number): number {
  f32View[0] = val;
  const x = u32View[0];
  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 112;
  let mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >> (1 - exp);
    return sign | ((mant + 0x00001000) >> 13);
  }
  if (exp >= 31) {
    return sign | 0x7bff; // clamp max finite half-float
  }
  return sign | (exp << 10) | ((mant + 0x00001000) >> 13);
}

function f16ToF32Single(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x03ff;

  if (exp === 0) {
    if (mant === 0) {
      u32View[0] = sign;
      return f32View[0];
    }
    // subnormal
    let m = mant;
    let e = -1;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e--;
    }
    m &= ~0x0400;
    u32View[0] = sign | ((e + 127 - 14) << 23) | (m << 13);
    return f32View[0];
  }
  if (exp === 31) {
    u32View[0] = sign | 0x7f800000 | (mant << 13);
    return f32View[0];
  }
  u32View[0] = sign | ((exp + 112) << 23) | (mant << 13);
  return f32View[0];
}

export function float32ToFloat16(input: Float32Array): Uint16Array {
  const out = new Uint16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = f32ToF16Single(input[i]);
  }
  return out;
}

export function float16ToFloat32(input: Uint16Array): Float32Array {
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = f16ToF32Single(input[i]);
  }
  return out;
}

// ============================================================================
// Lazy Modular TensorFlow.js Loader (WebGPU -> WebGL -> CPU Fallback)
// ============================================================================

let cachedTf: { core: typeof TfCore; layers: typeof TfLayers } | null = null;
const registeredBackends = new Set<string>();

async function loadTfModules() {
  if (!cachedTf) {
    const [core, layers] = await Promise.all([
      import('@tensorflow/tfjs-core'),
      import('@tensorflow/tfjs-layers'),
    ]);
    cachedTf = { core, layers };
  }
  return cachedTf;
}

function resolveBrowserWasmPath(): string | null {
  const loc =
    typeof window !== 'undefined'
      ? window.location
      : typeof self !== 'undefined'
        ? (self as unknown as { location?: { href?: string; origin?: string; pathname?: string; protocol?: string } })
            .location
        : undefined;
  if (!loc?.href || !loc.protocol) {
    return null;
  }
  if (loc.protocol === 'blob:') {
    if (loc.origin && /^https?:/i.test(loc.origin)) {
      return new URL('/wasm/', loc.origin).href;
    }
    return null;
  }
  if (!/^https?:$/i.test(loc.protocol)) {
    return null;
  }
  const path = loc.pathname ?? '';
  if (path.includes('/assets/')) {
    return new URL('../wasm/', loc.href).href;
  }
  if (path.includes('/src/ml/')) {
    return new URL('/wasm/', loc.origin ?? loc.href).href;
  }
  return new URL('./wasm/', loc.href).href;
}

export const AUTO_BENCHMARK_MIN_STEPS = 1000;
export type { BackendBenchmarkResult };

const BACKEND_LABELS: Record<'webgpu' | 'webgl' | 'wasm' | 'cpu', string> = {
  webgpu: 'WebGPU',
  webgl: 'WebGL',
  wasm: 'WASM (SIMD)',
  cpu: 'CPU (TF.js)',
};

async function tryActivateBackend(
  name: 'webgpu' | 'webgl' | 'wasm' | 'cpu'
): Promise<{ ok: boolean; reason?: string }> {
  const { core } = await loadTfModules();
  try {
    if (!registeredBackends.has(name)) {
      if (name === 'webgpu') {
        if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
          return { ok: false, reason: 'no navigator.gpu' };
        }
        await import('@tensorflow/tfjs-backend-webgpu');
      } else if (name === 'webgl') {
        if (typeof OffscreenCanvas === 'undefined' && typeof document === 'undefined') {
          return { ok: false, reason: 'no canvas API' };
        }
        await import('@tensorflow/tfjs-backend-webgl');
      } else if (name === 'wasm') {
        const wasmMod = await import('@tensorflow/tfjs-backend-wasm');
        const browserWasmPath = resolveBrowserWasmPath();
        if (browserWasmPath) {
          wasmMod.setWasmPaths(browserWasmPath, true);
        }
      } else {
        await import('@tensorflow/tfjs-backend-cpu');
      }
      registeredBackends.add(name);
    }
    const ok = await core.setBackend(name);
    if (!ok) {
      return { ok: false, reason: `setBackend(${name})=false` };
    }
    await core.ready();
    const active = core.getBackend();
    if (active !== name) {
      return { ok: false, reason: `active=${active}` };
    }
    return { ok: true };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, reason: msg.slice(0, 44) || 'init error' };
  }
}

async function ensureBackend(preferred: ComputeBackend): Promise<string> {
  if (preferred === 'cpu') {
    await tryActivateBackend('cpu');
    return 'CPU (TF.js)';
  }
  if (preferred === 'wasm') {
    if ((await tryActivateBackend('wasm')).ok) return 'WASM (SIMD)';
    await tryActivateBackend('cpu');
    return 'CPU (fallback)';
  }
  if (preferred === 'webgpu') {
    if ((await tryActivateBackend('webgpu')).ok) return 'WebGPU';
    if ((await tryActivateBackend('webgl')).ok) return 'WebGL (fallback)';
    if ((await tryActivateBackend('wasm')).ok) return 'WASM (fallback)';
    await tryActivateBackend('cpu');
    return 'CPU (fallback)';
  }
  if (preferred === 'webgl') {
    if ((await tryActivateBackend('webgl')).ok) return 'WebGL';
    if ((await tryActivateBackend('wasm')).ok) return 'WASM (fallback)';
    await tryActivateBackend('cpu');
    return 'CPU (fallback)';
  }

  // 'auto': WebGPU -> WebGL -> WASM (SIMD) -> CPU
  if ((await tryActivateBackend('webgpu')).ok) return 'WebGPU';
  if ((await tryActivateBackend('webgl')).ok) return 'WebGL';
  if ((await tryActivateBackend('wasm')).ok) return 'WASM (SIMD)';
  await tryActivateBackend('cpu');
  return 'CPU (TF.js)';
}

// ============================================================================
// Modular TF.js Model Builder (MLP, DeepCubeA ResNet-MLP, Cubie-Attention)
// ============================================================================

const NN_MAGIC = 0x43584e31; // "CXN1"

function mapActivation(act: NeuralArchConfig['activation']): 'relu' | 'elu' | 'selu' {
  if (act === 'elu') return 'elu';
  if (act === 'gelu') return 'selu'; // smooth GELU-like activation native in TF.js layers
  return 'relu';
}

function buildTfLayersModel(
  tf: { core: typeof TfCore; layers: typeof TfLayers },
  family: 'mlp' | 'resnet-mlp' | 'cubie-attention',
  inputDim: number,
  outputDim: number,
  cfg: NeuralArchConfig
): TfLayers.LayersModel {
  const L = tf.layers.layers;
  const act = mapActivation(cfg.activation);
  const input = tf.layers.input({ shape: [inputDim] });
  let x: TfLayers.SymbolicTensor = input;

  if (family === 'mlp') {
    const widths = cfg.hiddenUnits.length > 0 ? cfg.hiddenUnits : [128, 128];
    for (let i = 0; i < widths.length; i++) {
      x = L.dense({ units: widths[i], kernelInitializer: 'heNormal' }).apply(x) as TfLayers.SymbolicTensor;
      if (cfg.useLayerNorm) {
        x = L.layerNormalization().apply(x) as TfLayers.SymbolicTensor;
      }
      x = L.activation({ activation: act }).apply(x) as TfLayers.SymbolicTensor;
      if (cfg.dropout > 0) {
        x = L.dropout({ rate: Math.min(0.4, cfg.dropout) }).apply(x) as TfLayers.SymbolicTensor;
      }
    }
  } else if (family === 'resnet-mlp') {
    const width = cfg.hiddenUnits[0] ?? 128;
    const blocks = Math.max(1, Math.min(6, cfg.residualBlocks));

    // Input projection
    x = L.dense({ units: width, kernelInitializer: 'heNormal' }).apply(x) as TfLayers.SymbolicTensor;
    if (cfg.useLayerNorm) {
      x = L.layerNormalization().apply(x) as TfLayers.SymbolicTensor;
    }
    x = L.activation({ activation: act }).apply(x) as TfLayers.SymbolicTensor;

    // Residual MLP blocks (DeepCubeA / EfficientCube core block)
    for (let b = 0; b < blocks; b++) {
      const skip = x;
      let h = L.dense({ units: width, kernelInitializer: 'heNormal' }).apply(x) as TfLayers.SymbolicTensor;
      if (cfg.useLayerNorm) {
        h = L.layerNormalization().apply(h) as TfLayers.SymbolicTensor;
      }
      h = L.activation({ activation: act }).apply(h) as TfLayers.SymbolicTensor;
      if (cfg.dropout > 0) {
        h = L.dropout({ rate: Math.min(0.3, cfg.dropout) }).apply(h) as TfLayers.SymbolicTensor;
      }
      h = L.dense({ units: width, kernelInitializer: 'heNormal' }).apply(h) as TfLayers.SymbolicTensor;
      x = L.add().apply([skip, h]) as TfLayers.SymbolicTensor;
      if (cfg.useLayerNorm) {
        x = L.layerNormalization().apply(x) as TfLayers.SymbolicTensor;
      }
      x = L.activation({ activation: act }).apply(x) as TfLayers.SymbolicTensor;
    }
  } else {
    // Cubie-Attention (Mini-Transformer over 20 movable cubie tokens)
    const numTokens = 20;
    const dModel = Math.max(16, Math.min(64, cfg.attentionDim));

    const proj = L
      .dense({ units: numTokens * dModel, kernelInitializer: 'glorotUniform' })
      .apply(x) as TfLayers.SymbolicTensor;
    let tokens = L.reshape({ targetShape: [numTokens, dModel] }).apply(proj) as TfLayers.SymbolicTensor;

    const q = L.dense({ units: dModel }).apply(tokens) as TfLayers.SymbolicTensor;
    const k = L.dense({ units: dModel }).apply(tokens) as TfLayers.SymbolicTensor;
    const v = L.dense({ units: dModel }).apply(tokens) as TfLayers.SymbolicTensor;

    const scores = L.dot({ axes: 2 }).apply([q, k]) as TfLayers.SymbolicTensor;
    const attnWeights = L.softmax({ axis: -1 }).apply(scores) as TfLayers.SymbolicTensor;
    const context = L.dot({ axes: [2, 1] }).apply([attnWeights, v]) as TfLayers.SymbolicTensor;
    const outProj = L.dense({ units: dModel }).apply(context) as TfLayers.SymbolicTensor;

    tokens = L.add().apply([tokens, outProj]) as TfLayers.SymbolicTensor;
    if (cfg.useLayerNorm) {
      tokens = L.layerNormalization().apply(tokens) as TfLayers.SymbolicTensor;
    }

    let ff = L.dense({ units: dModel * 2, activation: act }).apply(tokens) as TfLayers.SymbolicTensor;
    ff = L.dense({ units: dModel }).apply(ff) as TfLayers.SymbolicTensor;
    tokens = L.add().apply([tokens, ff]) as TfLayers.SymbolicTensor;
    if (cfg.useLayerNorm) {
      tokens = L.layerNormalization().apply(tokens) as TfLayers.SymbolicTensor;
    }

    x = L.globalAveragePooling1d().apply(tokens) as TfLayers.SymbolicTensor;
    x = L.dense({ units: dModel * 2, activation: act }).apply(x) as TfLayers.SymbolicTensor;
  }

  const output = L.dense({ units: outputDim, kernelInitializer: 'glorotUniform' }).apply(x) as TfLayers.SymbolicTensor;
  return tf.layers.model({ inputs: input, outputs: output });
}

export class NeuralModel implements TrainableModel {
  readonly family: ModelFamily;
  readonly encoding: FeatureEncoding;
  readonly actionSpace: 12 | 18;
  readonly outputMode: ModelOutputMode;
  readonly quantization = 'float16' as const;

  readonly predictPolicyBatch?: (states: FaceletArray[]) => Promise<Float32Array[]>;
  readonly predictQBatch?: (states: FaceletArray[]) => Promise<Float32Array[]>;
  readonly predictValueBatch?: (states: FaceletArray[]) => Promise<Float32Array>;
  readonly trainPolicyBatch?: (
    states: FaceletArray[],
    targetActions: Int32Array,
    options?: TrainBatchOptions
  ) => Promise<number>;
  readonly trainQBatch?: (
    states: FaceletArray[],
    actions: Int32Array,
    targetQ: Float32Array,
    options?: TrainBatchOptions
  ) => Promise<number>;
  readonly trainValueBatch?: (
    states: FaceletArray[],
    targetValues: Float32Array,
    options?: TrainBatchOptions
  ) => Promise<number>;

  private readonly tf: { core: typeof TfCore; layers: typeof TfLayers };
  private readonly dim: number;
  private readonly model: TfLayers.LayersModel;
  private readonly optimizer: TfCore.Optimizer;
  private lastLoss = 0;

  constructor(
    tf: { core: typeof TfCore; layers: typeof TfLayers },
    family: 'mlp' | 'resnet-mlp' | 'cubie-attention',
    encoding: FeatureEncoding,
    actionSpace: 12 | 18,
    outputMode: ModelOutputMode,
    cfg: NeuralArchConfig
  ) {
    this.tf = tf;
    this.family = family;
    this.encoding = encoding;
    this.actionSpace = actionSpace;
    this.outputMode = outputMode;
    this.dim = getFeatureDimension(encoding);
    const outDim = outputMode === 'value' ? 1 : actionSpace;
    this.model = buildTfLayersModel(tf, family, this.dim, outDim, cfg);
    this.optimizer = tf.core.train.adam(cfg.learningRate);

    if (outputMode === 'value') {
      this.predictValueBatch = this._predictValueBatch.bind(this);
      this.trainValueBatch = this._trainValueBatch.bind(this);
    } else {
      this.predictPolicyBatch = this._predictPolicyBatch.bind(this);
      this.predictQBatch = this._predictQBatch.bind(this);
      this.trainPolicyBatch = this._trainPolicyBatch.bind(this);
      this.trainQBatch = this._trainQBatch.bind(this);
    }
  }

  getParamCount(): number {
    return this.model.countParams();
  }

  setLearningRate(lr: number): void {
    (this.optimizer as unknown as { learningRate: number }).learningRate = lr;
  }

  private async _predictPolicyBatch(states: FaceletArray[]): Promise<Float32Array[]> {
    const { core } = this.tf;
    const X = encodeBatch(states, this.encoding);
    const probsTensor = core.tidy(() => {
      const xTensor = core.tensor2d(X, [states.length, this.dim]);
      const logits = this.model.predict(xTensor) as TfCore.Tensor2D;
      return core.softmax(logits, -1);
    });

    let probsFlat: Float32Array;
    try {
      probsFlat = (await probsTensor.data()) as Float32Array;
    } finally {
      probsTensor.dispose();
    }

    const out: Float32Array[] = [];
    for (let i = 0; i < states.length; i++) {
      out.push(probsFlat.slice(i * this.actionSpace, (i + 1) * this.actionSpace));
    }
    return out;
  }

  private async _predictQBatch(states: FaceletArray[]): Promise<Float32Array[]> {
    const { core } = this.tf;
    const X = encodeBatch(states, this.encoding);
    const qTensor = core.tidy(() => {
      const xTensor = core.tensor2d(X, [states.length, this.dim]);
      return this.model.predict(xTensor) as TfCore.Tensor2D;
    });

    let qFlat: Float32Array;
    try {
      qFlat = (await qTensor.data()) as Float32Array;
    } finally {
      qTensor.dispose();
    }

    const out: Float32Array[] = [];
    for (let i = 0; i < states.length; i++) {
      out.push(qFlat.slice(i * this.actionSpace, (i + 1) * this.actionSpace));
    }
    return out;
  }

  private async _predictValueBatch(states: FaceletArray[]): Promise<Float32Array> {
    const { core } = this.tf;
    const X = encodeBatch(states, this.encoding);
    const clampedTensor = core.tidy(() => {
      const xTensor = core.tensor2d(X, [states.length, this.dim]);
      const pred = this.model.predict(xTensor) as TfCore.Tensor2D;
      return core.relu(pred);
    });

    try {
      const raw = await clampedTensor.data();
      return Float32Array.from(raw);
    } finally {
      clampedTensor.dispose();
    }
  }

  private async _trainPolicyBatch(
    states: FaceletArray[],
    targetActions: Int32Array,
    options?: TrainBatchOptions
  ): Promise<number> {
    const { core } = this.tf;
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);
    const shouldReadLoss = options?.readLoss !== false;

    if (!shouldReadLoss) {
      core.tidy(() => {
        const xTensor = core.tensor2d(X, [n, this.dim]);
        const yIdx = core.tensor1d(targetActions, 'int32');
        const yOneHot = core.oneHot(yIdx, this.actionSpace);
        this.optimizer.minimize(() => {
          const logits = this.model.apply(xTensor, { training: true }) as TfCore.Tensor2D;
          return core.mean(core.losses.softmaxCrossEntropy(yOneHot, logits)) as TfCore.Scalar;
        }, false);
      });
      return this.lastLoss;
    }

    const lossTensor = core.tidy(() => {
      const xTensor = core.tensor2d(X, [n, this.dim]);
      const yIdx = core.tensor1d(targetActions, 'int32');
      const yOneHot = core.oneHot(yIdx, this.actionSpace);

      const loss = this.optimizer.minimize(() => {
        const logits = this.model.apply(xTensor, { training: true }) as TfCore.Tensor2D;
        return core.mean(core.losses.softmaxCrossEntropy(yOneHot, logits)) as TfCore.Scalar;
      }, true);
      return loss ?? core.scalar(0);
    });

    try {
      const vals = await lossTensor.data();
      this.lastLoss = Number(vals[0]);
      return this.lastLoss;
    } finally {
      lossTensor.dispose();
    }
  }

  private async _trainValueBatch(
    states: FaceletArray[],
    targetValues: Float32Array,
    options?: TrainBatchOptions
  ): Promise<number> {
    const { core } = this.tf;
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);
    const shouldReadLoss = options?.readLoss !== false;

    if (!shouldReadLoss) {
      core.tidy(() => {
        const xTensor = core.tensor2d(X, [n, this.dim]);
        const yTensor = core.tensor2d(targetValues, [n, 1]);
        this.optimizer.minimize(() => {
          const preds = this.model.apply(xTensor, { training: true }) as TfCore.Tensor2D;
          return core.mean(core.losses.meanSquaredError(yTensor, preds)) as TfCore.Scalar;
        }, false);
      });
      return this.lastLoss;
    }

    const lossTensor = core.tidy(() => {
      const xTensor = core.tensor2d(X, [n, this.dim]);
      const yTensor = core.tensor2d(targetValues, [n, 1]);

      const loss = this.optimizer.minimize(() => {
        const preds = this.model.apply(xTensor, { training: true }) as TfCore.Tensor2D;
        return core.mean(core.losses.meanSquaredError(yTensor, preds)) as TfCore.Scalar;
      }, true);
      return loss ?? core.scalar(0);
    });

    try {
      const vals = await lossTensor.data();
      this.lastLoss = Number(vals[0]);
      return this.lastLoss;
    } finally {
      lossTensor.dispose();
    }
  }

  private async _trainQBatch(
    states: FaceletArray[],
    actions: Int32Array,
    targetQ: Float32Array,
    options?: TrainBatchOptions
  ): Promise<number> {
    const { core } = this.tf;
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);
    const shouldReadLoss = options?.readLoss !== false;

    if (!shouldReadLoss) {
      core.tidy(() => {
        const xTensor = core.tensor2d(X, [n, this.dim]);
        const aIdx = core.tensor1d(actions, 'int32');
        const aMask = core.oneHot(aIdx, this.actionSpace);
        const yTarget = core.tensor1d(targetQ, 'float32');
        this.optimizer.minimize(() => {
          const qAll = this.model.apply(xTensor, { training: true }) as TfCore.Tensor2D;
          const qTaken = core.sum(core.mul(qAll, aMask), -1);
          return core.mean(core.losses.huberLoss(yTarget, qTaken)) as TfCore.Scalar;
        }, false);
      });
      return this.lastLoss;
    }

    const lossTensor = core.tidy(() => {
      const xTensor = core.tensor2d(X, [n, this.dim]);
      const aIdx = core.tensor1d(actions, 'int32');
      const aMask = core.oneHot(aIdx, this.actionSpace);
      const yTarget = core.tensor1d(targetQ, 'float32');

      const loss = this.optimizer.minimize(() => {
        const qAll = this.model.apply(xTensor, { training: true }) as TfCore.Tensor2D;
        const qTaken = core.sum(core.mul(qAll, aMask), -1);
        return core.mean(core.losses.huberLoss(yTarget, qTaken)) as TfCore.Scalar;
      }, true);
      return loss ?? core.scalar(0);
    });

    try {
      const vals = await lossTensor.data();
      this.lastLoss = Number(vals[0]);
      return this.lastLoss;
    } finally {
      lossTensor.dispose();
    }
  }

  /** Serializes all layer weights into a compact Float16 binary ArrayBuffer */
  async serialize(): Promise<ArrayBuffer> {
    const weights = this.model.getWeights();
    const packedChunks: Uint16Array[] = [];
    let totalElements = 0;

    for (const w of weights) {
      const f32 = (await w.data()) as Float32Array;
      const f16 = float32ToFloat16(f32);
      packedChunks.push(f16);
      totalElements += f16.length;
    }

    // Header: magic(4) + numTensors(4) + per-tensor length(4 * numTensors) + Float16 payload
    const headerBytes = 8 + weights.length * 4;
    const buf = new ArrayBuffer(headerBytes + totalElements * 2);
    const view = new DataView(buf);
    view.setUint32(0, NN_MAGIC, true);
    view.setUint32(4, weights.length, true);

    let pos = 8;
    for (let i = 0; i < packedChunks.length; i++) {
      view.setUint32(pos, packedChunks[i].length, true);
      pos += 4;
    }

    const outU16 = new Uint16Array(buf, headerBytes);
    let offset = 0;
    for (const chunk of packedChunks) {
      outU16.set(chunk, offset);
      offset += chunk.length;
    }
    return buf;
  }

  loadFloat16Weights(buffer: ArrayBuffer): void {
    const { core } = this.tf;
    const view = new DataView(buffer);
    if (view.getUint32(0, true) !== NN_MAGIC) {
      throw new Error('Invalid NeuralModel Float16 binary payload');
    }
    const numTensors = view.getUint32(4, true);
    const modelWeights = this.model.getWeights();
    if (numTensors !== modelWeights.length) {
      throw new Error(
        `Weight tensor count mismatch: expected ${modelWeights.length}, got ${numTensors}`
      );
    }

    const lengths: number[] = [];
    let pos = 8;
    for (let i = 0; i < numTensors; i++) {
      lengths.push(view.getUint32(pos, true));
      pos += 4;
    }

    const allU16 = new Uint16Array(buffer, pos);
    const restoredTensors: TfCore.Tensor[] = [];
    let offset = 0;
    for (let i = 0; i < numTensors; i++) {
      const len = lengths[i];
      const f32 = float16ToFloat32(allU16.subarray(offset, offset + len));
      restoredTensors.push(core.tensor(f32, modelWeights[i].shape, 'float32'));
      offset += len;
    }

    this.model.setWeights(restoredTensors);
    restoredTensors.forEach((t) => t.dispose());
  }

  dispose(): void {
    this.model.dispose();
    this.optimizer.dispose();
  }
}

/**
 * Benchmarks all compatible TF.js backends on the user's exact model architecture and batch size
 * (1 warmup step + 4 timed steps with a final GPU->CPU sync) and returns them sorted fastest-first.
 */
export async function benchmarkCompatibleBackends(
  config: TrainingConfig,
  outputMode: ModelOutputMode
): Promise<BackendBenchmarkResult[]> {
  const tf = await loadTfModules();
  const candidates: ('webgpu' | 'webgl' | 'wasm' | 'cpu')[] = [];

  if (typeof navigator !== 'undefined' && 'gpu' in navigator) candidates.push('webgpu');
  if (typeof OffscreenCanvas !== 'undefined' || typeof document !== 'undefined') {
    candidates.push('webgl');
  }
  candidates.push('wasm');
  if (candidates.length < 2) {
    candidates.push('cpu');
  }

  const batchSize = Math.max(16, config.batchSize);
  const solved = createSolvedFacelets();
  const states: FaceletArray[] = [];
  const targetActions = new Int32Array(batchSize);
  const targetValues = new Float32Array(batchSize);
  for (let i = 0; i < batchSize; i++) {
    const moveIdx = i % config.actionSpace;
    states.push(applyFaceletMoveByIndex(solved, moveIdx, config.actionSpace));
    targetActions[i] = moveIdx;
    targetValues[i] = 1;
  }

  const runProbeStep = async (probe: NeuralModel, readLoss: boolean) => {
    if (outputMode === 'value' && probe.trainValueBatch) {
      await probe.trainValueBatch(states, targetValues, { readLoss });
    } else if (probe.trainPolicyBatch) {
      await probe.trainPolicyBatch(states, targetActions, { readLoss });
    }
  };

  const results: BackendBenchmarkResult[] = [];
  const failed: BackendBenchmarkResult[] = [];
  const timedSteps = 4;

  for (const candidate of candidates) {
    const activation = await tryActivateBackend(candidate);
    if (!activation.ok) {
      failed.push({
        backend: candidate,
        label: BACKEND_LABELS[candidate],
        msPerStep: Infinity,
        stepsPerSec: 0,
        error: activation.reason ?? 'unavailable',
      });
      continue;
    }

    const probe = new NeuralModel(
      tf,
      config.modelFamily as 'mlp' | 'resnet-mlp' | 'cubie-attention',
      config.encoding,
      config.actionSpace,
      outputMode,
      config.neural
    );

    try {
      // Warmup step compiles shaders / WASM kernels and syncs
      await runProbeStep(probe, true);

      const t0 = performance.now();
      for (let s = 0; s < timedSteps - 1; s++) {
        await runProbeStep(probe, false);
      }
      // Final readLoss: true ensures async GPU queues flush before stopping the timer
      await runProbeStep(probe, true);
      const elapsedMs = Math.max(0.1, performance.now() - t0);
      const msPerStep = elapsedMs / timedSteps;
      const stepsPerSec = Number((1000 / msPerStep).toFixed(1));

      results.push({
        backend: candidate,
        label: BACKEND_LABELS[candidate],
        msPerStep,
        stepsPerSec,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'failed';
      failed.push({
        backend: candidate,
        label: BACKEND_LABELS[candidate],
        msPerStep: Infinity,
        stepsPerSec: 0,
        error: msg.slice(0, 48),
      });
    } finally {
      probe.dispose();
    }
  }

  results.sort((a, b) => a.msPerStep - b.msPerStep);
  return [...results, ...failed];
}

export async function createNeuralModel(
  config: TrainingConfig,
  outputMode: ModelOutputMode
): Promise<{
  model: NeuralModel;
  backendName: string;
  backendBenchmarks?: BackendBenchmarkResult[];
}> {
  const tf = await loadTfModules();
  let backendName: string;
  let backendBenchmarks: BackendBenchmarkResult[] | undefined;

  if (config.backend === 'auto' && config.totalSteps > AUTO_BENCHMARK_MIN_STEPS) {
    const bench = await benchmarkCompatibleBackends(config, outputMode);
    const valid = bench.filter((b) => !b.error);
    if (valid.length > 0) {
      backendBenchmarks = bench;
      const winner = valid[0];
      await tryActivateBackend(winner.backend);
      backendName = `${winner.label} (best · ${winner.stepsPerSec}/s)`;
    } else {
      backendName = await ensureBackend('auto');
    }
  } else {
    backendName = await ensureBackend(config.backend);
  }

  const model = new NeuralModel(
    tf,
    config.modelFamily as 'mlp' | 'resnet-mlp' | 'cubie-attention',
    config.encoding,
    config.actionSpace,
    outputMode,
    config.neural
  );
  return { model, backendName, backendBenchmarks };
}

export async function resumeNeuralModel(
  config: TrainingConfig,
  outputMode: ModelOutputMode,
  resumeMeta: ModelArtifactMeta,
  resumeBlob: ArrayBuffer
): Promise<{
  model: NeuralModel;
  backendName: string;
  backendBenchmarks?: BackendBenchmarkResult[];
}> {
  const mergedConfig: TrainingConfig = {
    ...config,
    modelFamily: resumeMeta.modelFamily,
    encoding: resumeMeta.encoding,
    actionSpace: resumeMeta.actionSpace,
    neural: resumeMeta.neuralConfig
      ? {
          ...resumeMeta.neuralConfig,
          learningRate: config.neural.learningRate,
        }
      : config.neural,
  };
  const created = await createNeuralModel(mergedConfig, outputMode);
  created.model.loadFloat16Weights(resumeBlob);
  return created;
}

export async function deserializeNeuralModel(
  meta: ModelArtifactMeta,
  buffer: ArrayBuffer,
  backend: ComputeBackend = 'auto'
): Promise<{ model: NeuralModel; backendName: string }> {
  const tf = await loadTfModules();
  const backendName = await ensureBackend(backend);
  const outputMode: ModelOutputMode = meta.paradigm === 'adi' ? 'value' : 'policy';
  const model = new NeuralModel(
    tf,
    meta.modelFamily as 'mlp' | 'resnet-mlp' | 'cubie-attention',
    meta.encoding,
    meta.actionSpace,
    outputMode,
    meta.neuralConfig ?? {
      hiddenUnits: [128, 128],
      residualBlocks: 2,
      activation: 'relu',
      useLayerNorm: true,
      dropout: 0,
      attentionDim: 32,
      attentionHeads: 2,
      learningRate: 0.002,
    }
  );
  model.loadFloat16Weights(buffer);
  return { model, backendName };
}
