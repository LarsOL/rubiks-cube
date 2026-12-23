import { DBSchema, IDBPDatabase, openDB } from 'idb';
import { ModelArtifactMeta } from '../types';

interface CubexMlDb extends DBSchema {
  meta: {
    key: string;
    value: ModelArtifactMeta;
  };
  blobs: {
    key: string;
    value: ArrayBuffer;
  };
}

const DB_NAME = 'cubex-ml-models';
const DB_VERSION = 1;
const FILE_MAGIC = 0x43584d31; // "CXM1"

let dbPromise: Promise<IDBPDatabase<CubexMlDb>> | null = null;

async function getDb(): Promise<IDBPDatabase<CubexMlDb> | null> {
  if (typeof indexedDB === 'undefined') return null;
  if (!dbPromise) {
    dbPromise = openDB<CubexMlDb>(DB_NAME, DB_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains('meta')) {
          db.createObjectStore('meta', { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains('blobs')) {
          db.createObjectStore('blobs');
        }
      },
    });
  }
  return dbPromise;
}

export async function saveUserModel(
  meta: ModelArtifactMeta,
  blob: ArrayBuffer
): Promise<void> {
  const db = await getDb();
  if (!db) return;
  const tx = db.transaction(['meta', 'blobs'], 'readwrite');
  await Promise.all([
    tx.objectStore('meta').put({ ...meta, source: 'user', sizeBytes: blob.byteLength }),
    tx.objectStore('blobs').put(blob, meta.id),
    tx.done,
  ]);
}

export async function listUserModelMetas(): Promise<ModelArtifactMeta[]> {
  const db = await getDb();
  if (!db) return [];
  const all = await db.getAll('meta');
  return all.sort((a, b) => b.createdAt - a.createdAt);
}

export async function loadUserModelBlob(id: string): Promise<ArrayBuffer | null> {
  const db = await getDb();
  if (!db) return null;
  const blob = await db.get('blobs', id);
  return blob ?? null;
}

export async function renameUserModel(id: string, name: string): Promise<ModelArtifactMeta | null> {
  const db = await getDb();
  if (!db) return null;
  const existing = await db.get('meta', id);
  if (!existing) return null;
  const updated: ModelArtifactMeta = { ...existing, name: name.trim() || existing.name };
  await db.put('meta', updated);
  return updated;
}

export async function deleteUserModel(id: string): Promise<void> {
  const db = await getDb();
  if (!db) return;
  const tx = db.transaction(['meta', 'blobs'], 'readwrite');
  await Promise.all([
    tx.objectStore('meta').delete(id),
    tx.objectStore('blobs').delete(id),
    tx.done,
  ]);
}

/**
 * Packs a ModelArtifactMeta + binary weights ArrayBuffer into a single
 * portable `.cubex-model.bin` file for Export / Import & sharing.
 */
export function packModelFile(meta: ModelArtifactMeta, blob: ArrayBuffer): ArrayBuffer {
  const metaJson = new TextEncoder().encode(JSON.stringify(meta));
  const headerBytes = 8 + metaJson.byteLength;
  const paddedHeader = Math.ceil(headerBytes / 4) * 4;
  const out = new ArrayBuffer(paddedHeader + blob.byteLength);
  const view = new DataView(out);
  view.setUint32(0, FILE_MAGIC, true);
  view.setUint32(4, metaJson.byteLength, true);

  const bytes = new Uint8Array(out);
  bytes.set(metaJson, 8);
  bytes.set(new Uint8Array(blob), paddedHeader);
  return out;
}

export function unpackModelFile(buffer: ArrayBuffer): {
  meta: ModelArtifactMeta;
  blob: ArrayBuffer;
} {
  if (buffer.byteLength < 12) {
    throw new Error('File is too small to be a valid .cubex-model.bin');
  }
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== FILE_MAGIC) {
    throw new Error('Invalid .cubex-model.bin file header');
  }
  const metaLen = view.getUint32(4, true);
  const paddedHeader = Math.ceil((8 + metaLen) / 4) * 4;
  if (paddedHeader > buffer.byteLength) {
    throw new Error('Corrupted .cubex-model.bin metadata length');
  }

  const metaStr = new TextDecoder().decode(new Uint8Array(buffer, 8, metaLen));
  const meta = JSON.parse(metaStr) as ModelArtifactMeta;
  if (!meta || meta.version !== 1 || !meta.id || !meta.modelFamily) {
    throw new Error('Unsupported or malformed model metadata');
  }

  const blob = buffer.slice(paddedHeader);
  return { meta, blob };
}
