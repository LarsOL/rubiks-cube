import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createServer } from 'vite';

const outDir = resolve(process.cwd(), 'public/models');
mkdirSync(outDir, { recursive: true });

const filterArg = process.argv.find((a) => a.startsWith('--preset='));
const presetFilter = filterArg ? filterArg.split('=')[1] : null;

const server = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

try {
  const mod = await server.ssrLoadModule('/src/ml/offlineTrainer.ts');
  const presets = presetFilter
    ? mod.OFFLINE_PRESETS.filter((p) => p.id.includes(presetFilter) || p.fileSlug.includes(presetFilter))
    : mod.OFFLINE_PRESETS;

  if (presets.length === 0) {
    console.error(`No offline preset matched "${presetFilter}"`);
    process.exit(1);
  }

  const manifestEntries = [];

  for (const spec of presets) {
    console.log(`\n▶ Training pretrained preset: ${spec.config.name} (${spec.config.paradigm} / ${spec.config.modelFamily})...`);
    const t0 = performance.now();
    const { meta, blob, manifestEntry } = await mod.trainOfflinePreset(spec);
    const secs = ((performance.now() - t0) / 1000).toFixed(2);

    writeFileSync(resolve(outDir, `${spec.fileSlug}.json`), JSON.stringify(meta, null, 2));
    writeFileSync(resolve(outDir, `${spec.fileSlug}.bin`), Buffer.from(blob));
    manifestEntries.push(manifestEntry);

    const evalSummary = meta.evalByDepth
      .map((e) => `d${e.depth}:${Math.round(e.solveRate * 100)}%`)
      .join(' ');
    console.log(
      `  ✓ Saved ${spec.fileSlug}.bin (${manifestEntry.sizeKB} KB, ${meta.paramCount} params) in ${secs}s | Eval: ${evalSummary}`
    );
  }

  if (!presetFilter) {
    const manifest = { version: 1, models: manifestEntries };
    writeFileSync(resolve(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
    console.log(`\n✓ Updated public/models/manifest.json (${manifestEntries.length} pretrained models)`);
  }
} finally {
  await server.close();
}
