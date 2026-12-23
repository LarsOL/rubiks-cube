/**
 * Zero-dependency flat TypedArray CART Decision Tree engine.
 * Powers Random Forest, ExtraTrees, and GBDT with near-zero V8 GC pauses,
 * CPU cache locality, impurity-based feature importances, and compact binary serialization.
 */

export interface FlatTree {
  mode: 'regression' | 'classification';
  numClasses: number; // 1 for regression, 12 or 18 for classification
  nodeCount: number;
  /** Feature index split at each node; -1 denotes a leaf node */
  feature: Int16Array;
  threshold: Float32Array;
  left: Int32Array;
  right: Int32Array;
  /** Length = nodeCount * numClasses; leaf predictions stored at [nodeIdx * numClasses ..] */
  leafValues: Float32Array;
}

export interface FitTreeOptions {
  numFeatures: number;
  numClasses: number; // 1 for regression
  maxDepth: number;
  minSamplesSplit: number;
  maxFeatures: number;
  extraRandomized: boolean;
  rng: () => number;
  featureImportances?: Float64Array;
}

/**
 * Fits a single flat TypedArray CART regression tree on row-major X (n * numFeatures) and y (n).
 */
export function fitRegressionTree(
  X: Float32Array,
  y: Float32Array,
  sampleIndices: Int32Array,
  opts: FitTreeOptions
): FlatTree {
  const maxNodes = Math.min(4095, (1 << (opts.maxDepth + 1)) - 1);
  const feature = new Int16Array(maxNodes);
  feature.fill(-1);
  const threshold = new Float32Array(maxNodes);
  const left = new Int32Array(maxNodes);
  left.fill(-1);
  const right = new Int32Array(maxNodes);
  right.fill(-1);
  const leafValues = new Float32Array(maxNodes);

  let nextNodeId = 1;
  const { numFeatures, maxDepth, minSamplesSplit, maxFeatures, extraRandomized, rng } = opts;

  // Reusable feature candidate shuffle array
  const featPool = new Int32Array(numFeatures);
  for (let i = 0; i < numFeatures; i++) featPool[i] = i;

  const build = (nodeId: number, indices: Int32Array, depth: number) => {
    const n = indices.length;
    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const v = y[indices[i]];
      sum += v;
      sumSq += v * v;
    }
    const mean = n > 0 ? sum / n : 0;
    leafValues[nodeId] = mean;

    const variance = n > 0 ? Math.max(0, sumSq / n - mean * mean) : 0;
    if (
      depth >= maxDepth ||
      n < minSamplesSplit ||
      variance < 1e-7 ||
      nextNodeId + 2 >= maxNodes
    ) {
      return;
    }

    // Fisher-Yates partial shuffle to sample maxFeatures candidate features
    const k = Math.min(numFeatures, Math.max(1, maxFeatures));
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(rng() * (numFeatures - i));
      const tmp = featPool[i];
      featPool[i] = featPool[j];
      featPool[j] = tmp;
    }

    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeftCount = 0;

    const parentScore = (sum * sum) / n;

    for (let fi = 0; fi < k; fi++) {
      const f = featPool[fi];

      // Find min/max for this feature across current node's samples
      let minVal = Infinity;
      let maxVal = -Infinity;
      for (let i = 0; i < n; i++) {
        const xv = X[indices[i] * numFeatures + f];
        if (xv < minVal) minVal = xv;
        if (xv > maxVal) maxVal = xv;
      }
      if (maxVal - minVal < 1e-7) continue;

      // Test thresholds (1 random cutpoint for ExtraTrees, 4 quantile-spaced probes for RF/GBDT)
      const numProbes = extraRandomized ? 1 : maxVal - minVal <= 1.001 && minVal === 0 ? 2 : 4;
      for (let p = 0; p < numProbes; p++) {
        const thresh = extraRandomized
          ? minVal + rng() * (maxVal - minVal)
          : minVal + ((p + 1) / (numProbes + 1)) * (maxVal - minVal);

        let leftSum = 0;
        let leftCount = 0;
        for (let i = 0; i < n; i++) {
          const row = indices[i];
          if (X[row * numFeatures + f] <= thresh) {
            leftSum += y[row];
            leftCount++;
          }
        }
        const rightCount = n - leftCount;
        if (leftCount === 0 || rightCount === 0) continue;

        const rightSum = sum - leftSum;
        const gain = (leftSum * leftSum) / leftCount + (rightSum * rightSum) / rightCount - parentScore;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
          bestLeftCount = leftCount;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-7) return;

    if (opts.featureImportances) {
      opts.featureImportances[bestFeat] += bestGain;
    }

    const leftIdx = new Int32Array(bestLeftCount);
    const rightIdx = new Int32Array(n - bestLeftCount);
    let li = 0;
    let ri = 0;
    for (let i = 0; i < n; i++) {
      const row = indices[i];
      if (X[row * numFeatures + bestFeat] <= bestThresh) {
        leftIdx[li++] = row;
      } else {
        rightIdx[ri++] = row;
      }
    }

    const lId = nextNodeId++;
    const rId = nextNodeId++;
    feature[nodeId] = bestFeat;
    threshold[nodeId] = bestThresh;
    left[nodeId] = lId;
    right[nodeId] = rId;

    build(lId, leftIdx, depth + 1);
    build(rId, rightIdx, depth + 1);
  };

  build(0, sampleIndices, 0);

  return {
    mode: 'regression',
    numClasses: 1,
    nodeCount: nextNodeId,
    feature: feature.slice(0, nextNodeId),
    threshold: threshold.slice(0, nextNodeId),
    left: left.slice(0, nextNodeId),
    right: right.slice(0, nextNodeId),
    leafValues: leafValues.slice(0, nextNodeId),
  };
}

/**
 * Fits a single flat TypedArray CART multi-class classification tree (Gini criterion)
 * on row-major X (n * numFeatures) and integer class labels y (0..numClasses-1).
 */
export function fitClassificationTree(
  X: Float32Array,
  y: Int32Array,
  sampleIndices: Int32Array,
  opts: FitTreeOptions
): FlatTree {
  const { numFeatures, numClasses, maxDepth, minSamplesSplit, maxFeatures, extraRandomized, rng } =
    opts;
  const maxNodes = Math.min(4095, (1 << (opts.maxDepth + 1)) - 1);
  const feature = new Int16Array(maxNodes);
  feature.fill(-1);
  const threshold = new Float32Array(maxNodes);
  const left = new Int32Array(maxNodes);
  left.fill(-1);
  const right = new Int32Array(maxNodes);
  right.fill(-1);
  const leafValues = new Float32Array(maxNodes * numClasses);

  let nextNodeId = 1;
  const featPool = new Int32Array(numFeatures);
  for (let i = 0; i < numFeatures; i++) featPool[i] = i;

  const totalCounts = new Int32Array(numClasses);
  const leftCounts = new Int32Array(numClasses);

  const build = (nodeId: number, indices: Int32Array, depth: number) => {
    const n = indices.length;
    totalCounts.fill(0);
    for (let i = 0; i < n; i++) {
      totalCounts[y[indices[i]]]++;
    }

    const baseOut = nodeId * numClasses;
    let puritySumSq = 0;
    for (let c = 0; c < numClasses; c++) {
      const p = n > 0 ? totalCounts[c] / n : 1 / numClasses;
      leafValues[baseOut + c] = p;
      puritySumSq += p * p;
    }

    const gini = 1 - puritySumSq;
    if (
      depth >= maxDepth ||
      n < minSamplesSplit ||
      gini < 1e-6 ||
      nextNodeId + 2 >= maxNodes
    ) {
      return;
    }

    const k = Math.min(numFeatures, Math.max(1, maxFeatures));
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(rng() * (numFeatures - i));
      const tmp = featPool[i];
      featPool[i] = featPool[j];
      featPool[j] = tmp;
    }

    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeftCount = 0;
    const parentPurity = puritySumSq * n; // sum(count_c^2) / n

    for (let fi = 0; fi < k; fi++) {
      const f = featPool[fi];
      let minVal = Infinity;
      let maxVal = -Infinity;
      for (let i = 0; i < n; i++) {
        const xv = X[indices[i] * numFeatures + f];
        if (xv < minVal) minVal = xv;
        if (xv > maxVal) maxVal = xv;
      }
      if (maxVal - minVal < 1e-7) continue;

      const numProbes = extraRandomized ? 1 : maxVal - minVal <= 1.001 && minVal === 0 ? 2 : 3;
      for (let p = 0; p < numProbes; p++) {
        const thresh = extraRandomized
          ? minVal + rng() * (maxVal - minVal)
          : minVal + ((p + 1) / (numProbes + 1)) * (maxVal - minVal);

        leftCounts.fill(0);
        let leftCount = 0;
        for (let i = 0; i < n; i++) {
          const row = indices[i];
          if (X[row * numFeatures + f] <= thresh) {
            leftCounts[y[row]]++;
            leftCount++;
          }
        }
        const rightCount = n - leftCount;
        if (leftCount === 0 || rightCount === 0) continue;

        let leftSq = 0;
        let rightSq = 0;
        for (let c = 0; c < numClasses; c++) {
          const lc = leftCounts[c];
          const rc = totalCounts[c] - lc;
          leftSq += lc * lc;
          rightSq += rc * rc;
        }
        const gain = leftSq / leftCount + rightSq / rightCount - parentPurity;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
          bestLeftCount = leftCount;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-7) return;

    if (opts.featureImportances) {
      opts.featureImportances[bestFeat] += bestGain;
    }

    const leftIdx = new Int32Array(bestLeftCount);
    const rightIdx = new Int32Array(n - bestLeftCount);
    let li = 0;
    let ri = 0;
    for (let i = 0; i < n; i++) {
      const row = indices[i];
      if (X[row * numFeatures + bestFeat] <= bestThresh) {
        leftIdx[li++] = row;
      } else {
        rightIdx[ri++] = row;
      }
    }

    const lId = nextNodeId++;
    const rId = nextNodeId++;
    feature[nodeId] = bestFeat;
    threshold[nodeId] = bestThresh;
    left[nodeId] = lId;
    right[nodeId] = rId;

    build(lId, leftIdx, depth + 1);
    build(rId, rightIdx, depth + 1);
  };

  build(0, sampleIndices, 0);

  return {
    mode: 'classification',
    numClasses,
    nodeCount: nextNodeId,
    feature: feature.slice(0, nextNodeId),
    threshold: threshold.slice(0, nextNodeId),
    left: left.slice(0, nextNodeId),
    right: right.slice(0, nextNodeId),
    leafValues: leafValues.slice(0, nextNodeId * numClasses),
  };
}

export function predictTreeRegression(
  tree: FlatTree,
  features: Float32Array,
  rowOffset = 0
): number {
  let node = 0;
  while (tree.feature[node] !== -1) {
    const f = tree.feature[node];
    node = features[rowOffset + f] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
  }
  return tree.leafValues[node];
}

export function accumulateTreeClassification(
  tree: FlatTree,
  features: Float32Array,
  rowOffset: number,
  outProbs: Float32Array,
  weight = 1
): void {
  let node = 0;
  while (tree.feature[node] !== -1) {
    const f = tree.feature[node];
    node = features[rowOffset + f] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
  }
  const base = node * tree.numClasses;
  for (let c = 0; c < tree.numClasses; c++) {
    outProbs[c] += tree.leafValues[base + c] * weight;
  }
}

const TREE_MAGIC = 0x43585431; // "CXT1"

/** Packs an ensemble of FlatTrees + optional bias/learningRate into a compact binary ArrayBuffer */
export function serializeFlatTrees(
  trees: FlatTree[],
  baseBias: number,
  shrinkage: number
): ArrayBuffer {
  let totalBytes = 20; // header: magic(4) + count(4) + mode(4) + bias(4) + shrinkage(4)
  for (const t of trees) {
    // per tree: nodeCount(4) + numClasses(4) + aligned feature(2*n padded to 4) + threshold(4*n) + left(4*n) + right(4*n) + leafValues(4*n*C)
    const featBytes = Math.ceil((t.nodeCount * 2) / 4) * 4;
    totalBytes += 8 + featBytes + t.nodeCount * 12 + t.nodeCount * t.numClasses * 4;
  }

  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  let pos = 0;

  view.setUint32(pos, TREE_MAGIC, true);
  pos += 4;
  view.setUint32(pos, trees.length, true);
  pos += 4;
  view.setUint32(pos, trees[0]?.mode === 'classification' ? 1 : 0, true);
  pos += 4;
  view.setFloat32(pos, baseBias, true);
  pos += 4;
  view.setFloat32(pos, shrinkage, true);
  pos += 4;

  const bytes = new Uint8Array(buf);
  for (const t of trees) {
    view.setUint32(pos, t.nodeCount, true);
    pos += 4;
    view.setUint32(pos, t.numClasses, true);
    pos += 4;

    const featRaw = new Uint8Array(t.feature.buffer, t.feature.byteOffset, t.nodeCount * 2);
    bytes.set(featRaw, pos);
    pos += Math.ceil((t.nodeCount * 2) / 4) * 4;

    bytes.set(new Uint8Array(t.threshold.buffer, t.threshold.byteOffset, t.nodeCount * 4), pos);
    pos += t.nodeCount * 4;

    bytes.set(new Uint8Array(t.left.buffer, t.left.byteOffset, t.nodeCount * 4), pos);
    pos += t.nodeCount * 4;

    bytes.set(new Uint8Array(t.right.buffer, t.right.byteOffset, t.nodeCount * 4), pos);
    pos += t.nodeCount * 4;

    const lvBytes = t.nodeCount * t.numClasses * 4;
    bytes.set(new Uint8Array(t.leafValues.buffer, t.leafValues.byteOffset, lvBytes), pos);
    pos += lvBytes;
  }

  return buf;
}

export function deserializeFlatTrees(buffer: ArrayBuffer): {
  trees: FlatTree[];
  baseBias: number;
  shrinkage: number;
} {
  const view = new DataView(buffer);
  let pos = 0;

  const magic = view.getUint32(pos, true);
  pos += 4;
  if (magic !== TREE_MAGIC) {
    throw new Error('Invalid FlatTree binary payload');
  }
  const treeCount = view.getUint32(pos, true);
  pos += 4;
  const modeFlag = view.getUint32(pos, true);
  pos += 4;
  const baseBias = view.getFloat32(pos, true);
  pos += 4;
  const shrinkage = view.getFloat32(pos, true);
  pos += 4;

  const mode: 'regression' | 'classification' = modeFlag === 1 ? 'classification' : 'regression';
  const trees: FlatTree[] = [];

  for (let t = 0; t < treeCount; t++) {
    const nodeCount = view.getUint32(pos, true);
    pos += 4;
    const numClasses = view.getUint32(pos, true);
    pos += 4;

    const feature = new Int16Array(buffer.slice(pos, pos + nodeCount * 2));
    pos += Math.ceil((nodeCount * 2) / 4) * 4;

    const threshold = new Float32Array(buffer.slice(pos, pos + nodeCount * 4));
    pos += nodeCount * 4;

    const left = new Int32Array(buffer.slice(pos, pos + nodeCount * 4));
    pos += nodeCount * 4;

    const right = new Int32Array(buffer.slice(pos, pos + nodeCount * 4));
    pos += nodeCount * 4;

    const lvBytes = nodeCount * numClasses * 4;
    const leafValues = new Float32Array(buffer.slice(pos, pos + lvBytes));
    pos += lvBytes;

    trees.push({ mode, numClasses, nodeCount, feature, threshold, left, right, leafValues });
  }

  return { trees, baseBias, shrinkage };
}
