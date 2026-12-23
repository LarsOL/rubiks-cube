import { ModelArtifactMeta, PretrainedManifest, PretrainedManifestEntry } from '../types';

const pretrainedCache = new Map<string, { meta: ModelArtifactMeta; blob: ArrayBuffer }>();

export async function fetchPretrainedManifest(): Promise<PretrainedManifestEntry[]> {
  if (typeof fetch === 'undefined') return [];
  try {
    const res = await fetch('./models/manifest.json');
    if (!res.ok) return [];
    const manifest = (await res.json()) as PretrainedManifest;
    if (!manifest || manifest.version !== 1 || !Array.isArray(manifest.models)) return [];
    return manifest.models;
  } catch {
    return [];
  }
}

export async function loadPretrainedModel(
  entry: PretrainedManifestEntry
): Promise<{ meta: ModelArtifactMeta; blob: ArrayBuffer }> {
  const cached = pretrainedCache.get(entry.id);
  if (cached) return cached;

  const [metaRes, blobRes] = await Promise.all([fetch(entry.metaUrl), fetch(entry.weightsUrl)]);
  if (!metaRes.ok || !blobRes.ok) {
    throw new Error(`Failed to fetch pretrained model "${entry.name}"`);
  }

  const meta = (await metaRes.json()) as ModelArtifactMeta;
  const blob = await blobRes.arrayBuffer();
  const payload = { meta, blob };
  pretrainedCache.set(entry.id, payload);
  return payload;
}
