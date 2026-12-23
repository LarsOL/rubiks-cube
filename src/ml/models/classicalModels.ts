import { FaceletArray } from '../../core/cubeEngine';
import { createRng } from '../env';
import { encodeBatch, getFeatureDimension, getFeatureNames } from '../features';
import {
  FeatureEncoding,
  FeatureImportanceItem,
  ModelArtifactMeta,
  ModelFamily,
  TreeArchConfig,
} from '../types';
import {
  accumulateTreeClassification,
  deserializeFlatTrees,
  fitClassificationTree,
  fitRegressionTree,
  FlatTree,
  predictTreeRegression,
  serializeFlatTrees,
} from './cartEngine';
import { ModelOutputMode, TrainableModel } from './types';

function formatFeatureImportances(
  raw: Float64Array,
  encoding: FeatureEncoding,
  topN = 12
): FeatureImportanceItem[] {
  let total = 0;
  for (let i = 0; i < raw.length; i++) total += raw[i];
  if (total <= 1e-12) return [];

  const names = getFeatureNames(encoding);
  const items: FeatureImportanceItem[] = [];
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] > 0) {
      items.push({
        featureIndex: i,
        name: names[i] ?? `Feature ${i}`,
        importance: raw[i] / total,
      });
    }
  }
  items.sort((a, b) => b.importance - a.importance);
  return items.slice(0, topN);
}

// ============================================================================
// 1. LinearModel (Online SGD Softmax Policy + Ridge Value + Linear Q-Function)
// ============================================================================
const LINEAR_MAGIC = 0x43584c31; // "CXL1"

export class LinearModel implements TrainableModel {
  readonly family: ModelFamily = 'linear';
  readonly encoding: FeatureEncoding;
  readonly actionSpace: 12 | 18;
  readonly outputMode: ModelOutputMode;
  readonly quantization = 'float32' as const;

  private readonly dim: number;
  private readonly lr: number;
  private readonly l2: number;
  private WPolicy: Float32Array; // actionSpace * dim
  private bPolicy: Float32Array; // actionSpace
  private wValue: Float32Array; // dim
  private bValue = 0;

  constructor(
    encoding: FeatureEncoding,
    actionSpace: 12 | 18,
    outputMode: ModelOutputMode,
    cfg: TreeArchConfig
  ) {
    this.encoding = encoding;
    this.actionSpace = actionSpace;
    this.outputMode = outputMode;
    this.dim = getFeatureDimension(encoding);
    this.lr = Math.min(0.25, Math.max(0.01, cfg.learningRate));
    this.l2 = cfg.l2Reg;
    this.WPolicy = new Float32Array(actionSpace * this.dim);
    this.bPolicy = new Float32Array(actionSpace);
    this.wValue = new Float32Array(this.dim);
  }

  getParamCount(): number {
    return this.WPolicy.length + this.bPolicy.length + this.wValue.length + 1;
  }

  async predictPolicyBatch(states: FaceletArray[]): Promise<Float32Array[]> {
    const X = encodeBatch(states, this.encoding);
    const out: Float32Array[] = [];
    for (let i = 0; i < states.length; i++) {
      const row = i * this.dim;
      const probs = new Float32Array(this.actionSpace);
      let maxLogit = -Infinity;
      for (let a = 0; a < this.actionSpace; a++) {
        let sum = this.bPolicy[a];
        const wOff = a * this.dim;
        for (let f = 0; f < this.dim; f++) {
          sum += this.WPolicy[wOff + f] * X[row + f];
        }
        probs[a] = sum;
        if (sum > maxLogit) maxLogit = sum;
      }
      let expSum = 0;
      for (let a = 0; a < this.actionSpace; a++) {
        probs[a] = Math.exp(probs[a] - maxLogit);
        expSum += probs[a];
      }
      for (let a = 0; a < this.actionSpace; a++) probs[a] /= expSum;
      out.push(probs);
    }
    return out;
  }

  async predictQBatch(states: FaceletArray[]): Promise<Float32Array[]> {
    const X = encodeBatch(states, this.encoding);
    const out: Float32Array[] = [];
    for (let i = 0; i < states.length; i++) {
      const row = i * this.dim;
      const q = new Float32Array(this.actionSpace);
      for (let a = 0; a < this.actionSpace; a++) {
        let sum = this.bPolicy[a];
        const wOff = a * this.dim;
        for (let f = 0; f < this.dim; f++) {
          sum += this.WPolicy[wOff + f] * X[row + f];
        }
        q[a] = sum;
      }
      out.push(q);
    }
    return out;
  }

  async predictValueBatch(states: FaceletArray[]): Promise<Float32Array> {
    const X = encodeBatch(states, this.encoding);
    const out = new Float32Array(states.length);
    for (let i = 0; i < states.length; i++) {
      const row = i * this.dim;
      let sum = this.bValue;
      for (let f = 0; f < this.dim; f++) {
        sum += this.wValue[f] * X[row + f];
      }
      out[i] = Math.max(0, sum);
    }
    return out;
  }

  async trainPolicyBatch(states: FaceletArray[], targetActions: Int32Array): Promise<number> {
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);
    const probs = await this.predictPolicyBatch(states);
    const scale = this.lr / n;
    let totalLoss = 0;

    for (let i = 0; i < n; i++) {
      const row = i * this.dim;
      const target = targetActions[i];
      const p = probs[i];
      totalLoss -= Math.log(Math.max(1e-7, p[target]));

      for (let a = 0; a < this.actionSpace; a++) {
        const grad = p[a] - (a === target ? 1 : 0);
        this.bPolicy[a] -= scale * grad;
        const wOff = a * this.dim;
        for (let f = 0; f < this.dim; f++) {
          const xv = X[row + f];
          if (xv !== 0) {
            this.WPolicy[wOff + f] -= scale * grad * xv;
          }
        }
      }
    }

    // L2 weight decay
    if (this.l2 > 0) {
      const decay = 1 - this.lr * this.l2;
      for (let i = 0; i < this.WPolicy.length; i++) this.WPolicy[i] *= decay;
    }

    return totalLoss / n;
  }

  async trainValueBatch(states: FaceletArray[], targetValues: Float32Array): Promise<number> {
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);
    const scale = (this.lr * 0.5) / n;
    let totalLoss = 0;

    for (let i = 0; i < n; i++) {
      const row = i * this.dim;
      let pred = this.bValue;
      for (let f = 0; f < this.dim; f++) pred += this.wValue[f] * X[row + f];
      const err = pred - targetValues[i];
      totalLoss += err * err;

      this.bValue -= scale * 2 * err;
      for (let f = 0; f < this.dim; f++) {
        const xv = X[row + f];
        if (xv !== 0) this.wValue[f] -= scale * 2 * err * xv;
      }
    }

    if (this.l2 > 0) {
      const decay = 1 - this.lr * this.l2;
      for (let i = 0; i < this.wValue.length; i++) this.wValue[i] *= decay;
    }
    return totalLoss / n;
  }

  async trainQBatch(
    states: FaceletArray[],
    actions: Int32Array,
    targetQ: Float32Array
  ): Promise<number> {
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);
    const scale = (this.lr * 0.25) / n;
    let totalLoss = 0;

    for (let i = 0; i < n; i++) {
      const row = i * this.dim;
      const a = actions[i];
      const wOff = a * this.dim;
      let pred = this.bPolicy[a];
      for (let f = 0; f < this.dim; f++) pred += this.WPolicy[wOff + f] * X[row + f];
      const err = Math.max(-10, Math.min(10, pred - targetQ[i]));
      totalLoss += err * err;

      this.bPolicy[a] -= scale * 2 * err;
      for (let f = 0; f < this.dim; f++) {
        const xv = X[row + f];
        if (xv !== 0) this.WPolicy[wOff + f] -= scale * 2 * err * xv;
      }
    }
    return totalLoss / n;
  }

  getFeatureImportances(): FeatureImportanceItem[] {
    const raw = new Float64Array(this.dim);
    for (let f = 0; f < this.dim; f++) {
      let mag = Math.abs(this.wValue[f]);
      for (let a = 0; a < this.actionSpace; a++) {
        mag += Math.abs(this.WPolicy[a * this.dim + f]);
      }
      raw[f] = mag;
    }
    return formatFeatureImportances(raw, this.encoding);
  }

  async serialize(): Promise<ArrayBuffer> {
    const headerBytes = 16; // magic, dim, actionSpace, bValue
    const total =
      headerBytes +
      this.WPolicy.byteLength +
      this.bPolicy.byteLength +
      this.wValue.byteLength;
    const buf = new ArrayBuffer(total);
    const view = new DataView(buf);
    view.setUint32(0, LINEAR_MAGIC, true);
    view.setUint32(4, this.dim, true);
    view.setUint32(8, this.actionSpace, true);
    view.setFloat32(12, this.bValue, true);

    const bytes = new Uint8Array(buf);
    let pos = headerBytes;
    bytes.set(new Uint8Array(this.WPolicy.buffer), pos);
    pos += this.WPolicy.byteLength;
    bytes.set(new Uint8Array(this.bPolicy.buffer), pos);
    pos += this.bPolicy.byteLength;
    bytes.set(new Uint8Array(this.wValue.buffer), pos);
    return buf;
  }

  static deserialize(meta: ModelArtifactMeta, buffer: ArrayBuffer): LinearModel {
    const view = new DataView(buffer);
    if (view.getUint32(0, true) !== LINEAR_MAGIC) {
      throw new Error('Invalid LinearModel binary payload');
    }
    const dim = view.getUint32(4, true);
    const actionSpace = view.getUint32(8, true) as 12 | 18;
    const bValue = view.getFloat32(12, true);
    const mode: ModelOutputMode =
      meta.paradigm === 'adi' ? 'value' : 'policy';
    const model = new LinearModel(
      meta.encoding,
      actionSpace,
      mode,
      meta.treeConfig ?? {
        numTrees: 1,
        maxDepth: 1,
        minSamplesSplit: 2,
        maxFeaturesRatio: 1,
        learningRate: 0.1,
        l2Reg: 0.01,
      }
    );
    let pos = 16;
    const wpBytes = actionSpace * dim * 4;
    model.WPolicy = new Float32Array(buffer.slice(pos, pos + wpBytes));
    pos += wpBytes;
    const bpBytes = actionSpace * 4;
    model.bPolicy = new Float32Array(buffer.slice(pos, pos + bpBytes));
    pos += bpBytes;
    model.wValue = new Float32Array(buffer.slice(pos, pos + dim * 4));
    model.bValue = bValue;
    return model;
  }

  dispose(): void {
    // Pure TypedArrays — automatically garbage collected
  }
}

// ============================================================================
// 2. ForestModel (Random Forest & ExtraTrees — Policy Classification OR Value Regression)
// ============================================================================
export class ForestModel implements TrainableModel {
  readonly family: ModelFamily;
  readonly encoding: FeatureEncoding;
  readonly actionSpace: 12 | 18;
  readonly outputMode: ModelOutputMode;
  readonly quantization = 'typed-tree' as const;

  private readonly dim: number;
  private readonly cfg: TreeArchConfig;
  private readonly extraRandomized: boolean;
  private readonly rng: () => number;
  private trees: FlatTree[] = [];
  private importances: Float64Array;

  constructor(
    family: 'random-forest' | 'extra-trees',
    encoding: FeatureEncoding,
    actionSpace: 12 | 18,
    outputMode: ModelOutputMode,
    cfg: TreeArchConfig,
    seed = 777
  ) {
    this.family = family;
    this.encoding = encoding;
    this.actionSpace = actionSpace;
    this.outputMode = outputMode;
    this.dim = getFeatureDimension(encoding);
    this.cfg = cfg;
    this.extraRandomized = family === 'extra-trees';
    this.rng = createRng(seed);
    this.importances = new Float64Array(this.dim);
  }

  getParamCount(): number {
    return this.trees.reduce((sum, t) => sum + t.nodeCount, 0);
  }

  async predictPolicyBatch(states: FaceletArray[]): Promise<Float32Array[]> {
    const X = encodeBatch(states, this.encoding);
    const out: Float32Array[] = [];
    const nTrees = this.trees.length;

    for (let i = 0; i < states.length; i++) {
      const probs = new Float32Array(this.actionSpace);
      if (nTrees === 0) {
        probs.fill(1 / this.actionSpace);
      } else {
        const row = i * this.dim;
        for (let t = 0; t < nTrees; t++) {
          accumulateTreeClassification(this.trees[t], X, row, probs, 1 / nTrees);
        }
        // Small epsilon smoothing prevents zero-prob collapse in Beam Search
        let sum = 0;
        for (let a = 0; a < this.actionSpace; a++) {
          probs[a] += 1e-4;
          sum += probs[a];
        }
        for (let a = 0; a < this.actionSpace; a++) probs[a] /= sum;
      }
      out.push(probs);
    }
    return out;
  }

  async predictValueBatch(states: FaceletArray[]): Promise<Float32Array> {
    const X = encodeBatch(states, this.encoding);
    const out = new Float32Array(states.length);
    const nTrees = this.trees.length;
    if (nTrees === 0) {
      out.fill(2);
      return out;
    }

    for (let i = 0; i < states.length; i++) {
      const row = i * this.dim;
      let sum = 0;
      for (let t = 0; t < nTrees; t++) {
        sum += predictTreeRegression(this.trees[t], X, row);
      }
      out[i] = Math.max(0, sum / nTrees);
    }
    return out;
  }

  async trainPolicyBatch(states: FaceletArray[], targetActions: Int32Array): Promise<number> {
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);

    // Bootstrap sample indices
    const indices = new Int32Array(n);
    for (let i = 0; i < n; i++) indices[i] = Math.floor(this.rng() * n);

    const maxFeatures = Math.max(2, Math.round(this.dim * this.cfg.maxFeaturesRatio));
    const tree = fitClassificationTree(X, targetActions, indices, {
      numFeatures: this.dim,
      numClasses: this.actionSpace,
      maxDepth: this.cfg.maxDepth,
      minSamplesSplit: this.cfg.minSamplesSplit,
      maxFeatures,
      extraRandomized: this.extraRandomized,
      rng: this.rng,
      featureImportances: this.importances,
    });

    this.trees.push(tree);
    if (this.trees.length > this.cfg.numTrees) {
      this.trees.shift();
    }

    // Compute batch cross-entropy loss of the current ensemble
    const probs = await this.predictPolicyBatch(states);
    let loss = 0;
    for (let i = 0; i < n; i++) {
      loss -= Math.log(Math.max(1e-6, probs[i][targetActions[i]]));
    }
    return loss / n;
  }

  async trainValueBatch(states: FaceletArray[], targetValues: Float32Array): Promise<number> {
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);

    const indices = new Int32Array(n);
    for (let i = 0; i < n; i++) indices[i] = Math.floor(this.rng() * n);

    const maxFeatures = Math.max(2, Math.round(this.dim * this.cfg.maxFeaturesRatio));
    const tree = fitRegressionTree(X, targetValues, indices, {
      numFeatures: this.dim,
      numClasses: 1,
      maxDepth: this.cfg.maxDepth,
      minSamplesSplit: this.cfg.minSamplesSplit,
      maxFeatures,
      extraRandomized: this.extraRandomized,
      rng: this.rng,
      featureImportances: this.importances,
    });

    this.trees.push(tree);
    if (this.trees.length > this.cfg.numTrees) {
      this.trees.shift();
    }

    const preds = await this.predictValueBatch(states);
    let mse = 0;
    for (let i = 0; i < n; i++) {
      const err = preds[i] - targetValues[i];
      mse += err * err;
    }
    return mse / n;
  }

  getFeatureImportances(): FeatureImportanceItem[] {
    return formatFeatureImportances(this.importances, this.encoding);
  }

  async serialize(): Promise<ArrayBuffer> {
    return serializeFlatTrees(this.trees, 0, 1);
  }

  static deserialize(meta: ModelArtifactMeta, buffer: ArrayBuffer): ForestModel {
    const { trees } = deserializeFlatTrees(buffer);
    const mode: ModelOutputMode =
      trees[0]?.mode === 'classification' ? 'policy' : 'value';
    const model = new ForestModel(
      meta.modelFamily === 'extra-trees' ? 'extra-trees' : 'random-forest',
      meta.encoding,
      meta.actionSpace,
      mode,
      meta.treeConfig ?? {
        numTrees: trees.length,
        maxDepth: 10,
        minSamplesSplit: 6,
        maxFeaturesRatio: 0.35,
        learningRate: 0.1,
        l2Reg: 0,
      }
    );
    model.trees = trees;
    return model;
  }

  dispose(): void {
    this.trees = [];
  }
}

// ============================================================================
// 3. GbdtModel (Gradient Boosted Decision Trees — Value Heuristic Regressor)
// ============================================================================
export class GbdtModel implements TrainableModel {
  readonly family: ModelFamily = 'gbdt';
  readonly encoding: FeatureEncoding;
  readonly actionSpace: 12 | 18;
  readonly outputMode: ModelOutputMode = 'value';
  readonly quantization = 'typed-tree' as const;

  private readonly dim: number;
  private readonly cfg: TreeArchConfig;
  private readonly rng: () => number;
  private baseBias = 0;
  private initialized = false;
  private trees: FlatTree[] = [];
  private importances: Float64Array;

  constructor(
    encoding: FeatureEncoding,
    actionSpace: 12 | 18,
    cfg: TreeArchConfig,
    seed = 999
  ) {
    this.encoding = encoding;
    this.actionSpace = actionSpace;
    this.dim = getFeatureDimension(encoding);
    this.cfg = cfg;
    this.rng = createRng(seed);
    this.importances = new Float64Array(this.dim);
  }

  getParamCount(): number {
    return this.trees.reduce((sum, t) => sum + t.nodeCount, 0);
  }

  async predictValueBatch(states: FaceletArray[]): Promise<Float32Array> {
    const X = encodeBatch(states, this.encoding);
    const out = new Float32Array(states.length);
    const lr = this.cfg.learningRate;

    for (let i = 0; i < states.length; i++) {
      const row = i * this.dim;
      let val = this.baseBias;
      for (let t = 0; t < this.trees.length; t++) {
        val += lr * predictTreeRegression(this.trees[t], X, row);
      }
      out[i] = Math.max(0, val);
    }
    return out;
  }

  async trainValueBatch(states: FaceletArray[], targetValues: Float32Array): Promise<number> {
    const n = states.length;
    if (n === 0) return 0;
    const X = encodeBatch(states, this.encoding);

    if (!this.initialized) {
      let mean = 0;
      for (let i = 0; i < n; i++) mean += targetValues[i];
      this.baseBias = mean / n;
      this.initialized = true;
    }

    // Compute current residuals: r_i = y_i - F(x_i)
    const preds = await this.predictValueBatch(states);
    const residuals = new Float32Array(n);
    const indices = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      residuals[i] = targetValues[i] - preds[i];
      indices[i] = i;
    }

    const maxFeatures = Math.max(3, Math.round(this.dim * Math.max(0.5, this.cfg.maxFeaturesRatio)));
    const tree = fitRegressionTree(X, residuals, indices, {
      numFeatures: this.dim,
      numClasses: 1,
      maxDepth: Math.min(6, this.cfg.maxDepth),
      minSamplesSplit: this.cfg.minSamplesSplit,
      maxFeatures,
      extraRandomized: false,
      rng: this.rng,
      featureImportances: this.importances,
    });

    this.trees.push(tree);

    // Recompute MSE after adding the boosted residual tree
    const after = await this.predictValueBatch(states);
    let mse = 0;
    for (let i = 0; i < n; i++) {
      const err = after[i] - targetValues[i];
      mse += err * err;
    }
    return mse / n;
  }

  getFeatureImportances(): FeatureImportanceItem[] {
    return formatFeatureImportances(this.importances, this.encoding);
  }

  async serialize(): Promise<ArrayBuffer> {
    return serializeFlatTrees(this.trees, this.baseBias, this.cfg.learningRate);
  }

  static deserialize(meta: ModelArtifactMeta, buffer: ArrayBuffer): GbdtModel {
    const { trees, baseBias, shrinkage } = deserializeFlatTrees(buffer);
    const model = new GbdtModel(meta.encoding, meta.actionSpace, {
      ...(meta.treeConfig ?? {
        numTrees: trees.length,
        maxDepth: 5,
        minSamplesSplit: 6,
        maxFeaturesRatio: 0.5,
        learningRate: shrinkage,
        l2Reg: 0,
      }),
      learningRate: shrinkage,
    });
    model.baseBias = baseBias;
    model.initialized = true;
    model.trees = trees;
    return model;
  }

  dispose(): void {
    this.trees = [];
  }
}

export function createClassicalModel(
  family: 'linear' | 'random-forest' | 'extra-trees' | 'gbdt',
  encoding: FeatureEncoding,
  actionSpace: 12 | 18,
  outputMode: ModelOutputMode,
  cfg: TreeArchConfig
): TrainableModel {
  if (family === 'linear') {
    return new LinearModel(encoding, actionSpace, outputMode, cfg);
  }
  if (family === 'gbdt') {
    return new GbdtModel(encoding, actionSpace, cfg);
  }
  return new ForestModel(family, encoding, actionSpace, outputMode, cfg);
}

export function deserializeClassicalModel(
  meta: ModelArtifactMeta,
  buffer: ArrayBuffer
): TrainableModel {
  if (meta.modelFamily === 'linear') {
    return LinearModel.deserialize(meta, buffer);
  }
  if (meta.modelFamily === 'gbdt') {
    return GbdtModel.deserialize(meta, buffer);
  }
  return ForestModel.deserialize(meta, buffer);
}
