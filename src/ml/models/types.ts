import { FaceletArray } from '../../core/cubeEngine';
import { ModelEvaluator } from '../search';
import { FeatureEncoding, FeatureImportanceItem, ModelFamily } from '../types';

export type ModelOutputMode = 'policy' | 'value' | 'dual';

export interface TrainBatchOptions {
  /** When false, skip async GPU->CPU loss tensor readback and return cached last loss */
  readLoss?: boolean;
}

export interface TrainableModel extends ModelEvaluator {
  readonly family: ModelFamily;
  readonly encoding: FeatureEncoding;
  readonly outputMode: ModelOutputMode;
  readonly quantization: 'float32' | 'float16' | 'typed-tree';
  getParamCount(): number;

  /** Train on a batch of states -> target action indices (EfficientCube / Imitation) */
  trainPolicyBatch?(
    states: FaceletArray[],
    targetActions: Int32Array,
    options?: TrainBatchOptions
  ): Promise<number>;

  /** Train on a batch of states -> scalar target cost-to-go / distance (DeepCubeA ADI) */
  trainValueBatch?(
    states: FaceletArray[],
    targetValues: Float32Array,
    options?: TrainBatchOptions
  ): Promise<number>;

  /** Train on a batch of states -> Q-values for taken actions (Double DQN) */
  trainQBatch?(
    states: FaceletArray[],
    actions: Int32Array,
    targetQ: Float32Array,
    options?: TrainBatchOptions
  ): Promise<number>;

  /** Predict raw Q-values per action for a batch of states (DQN) */
  predictQBatch?(states: FaceletArray[]): Promise<Float32Array[]>;

  /** Return top feature importances (if supported by model family) */
  getFeatureImportances?(): FeatureImportanceItem[];

  /** Dynamically adjust optimizer learning rate (e.g. cosine annealing) without resetting momentum */
  setLearningRate?(lr: number): void;

  /** Serialize weights/trees into a compact binary ArrayBuffer */
  serialize(): Promise<ArrayBuffer>;

  /** Release any GPU/TF.js buffers cleanly */
  dispose(): void;
}
