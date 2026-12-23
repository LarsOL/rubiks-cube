# Agent Guidelines — Cubex (`rubiks-cube`)

This guide captures engineering standards, architectural boundaries, and **non-obvious invariants/pitfalls** for agents and maintainers. Do not duplicate code details here — treat the linked source files as the source of truth.

---

## 1. Non-Negotiable Engineering Rules

1. **Strict TDD (Red → Green → Refactor)**: Write failing tests before implementing features or bug fixes, make them pass with minimal clean code, then refactor.
2. **Test Everything You Touch**: Every logic change requires corresponding tests (happy paths, group-theory invariants, edge cases, regressions).
3. **Completion Gate**: Never treat a task as done until `npm test`, `npm run bench`, and `npm run build` (`tsc -b && vite build`) all pass with zero errors. For major 3D changes, also verify `http://localhost:5173/?bench=1` reports `budget.passed: true`.
4. **Runtime & Toolchain**: Target **Node.js 26 LTS** (`.nvmrc`), **ESNext** (`tsconfig.json`, `vite.config.ts`), and 100% client-side static hostability (`dist/` with `base: './'`, zero runtime external asset fetches).
5. **Browser-Only TypeScript in `src/`**: `tsconfig.json` intentionally omits `@types/node`. Keep all `src/**/*.ts` and `src/**/*.test.ts` files browser-compatible (no `node:fs` / `process` imports in `src/`); Node-only tooling lives in `scripts/`.

---

## 2. Critical Architectural Invariants & Non-Obvious Gotchas

### Core Engine & State
- **Single Unified Cube Engine ([src/core/cubeEngine.ts](src/core/cubeEngine.ts))**: Do not create a second move engine. The fast `Uint8Array(54)` facelet permutation tables (`applyFaceletMoveByIndex`, `QTM_MOVES`, `HTM_MOVES`) are precomputed directly from `SLICE_SPECS` + `rotateVec`, guaranteeing 1:1 parity with immutable `CubeState` (verified by [cubeEngine.test.ts](src/core/cubeEngine.test.ts)).
- **Scramble Semantics ([src/store/useCubeStore.ts](src/store/useCubeStore.ts))**: `scramble(depth?)` resets from `createSolvedCube()` before applying moves so low-depth ML testing produces an exact scramble depth rather than stacking onto prior scrambles. `scrambleDepth` is persisted in [src/store/persistence.ts](src/store/persistence.ts).
- **Reactive `solverRegistry` Snapshots ([src/solvers/registry.ts](src/solvers/registry.ts))**: `SolverPanel` consumes `solverRegistry.list()` via React's `useSyncExternalStore`. `list()` MUST return a referentially stable cached array that is only replaced on `register()`/`unregister()`, or React will enter an infinite render loop.
- **Color-Neutral Conjugation ([src/solvers/colorNeutral.ts](src/solvers/colorNeutral.ts))**: `beginnerSolver` and `cfopSolver` score all 6 faces for existing cross/F2L progress (including 1-turn-offset crosses), conjugate the winning face to virtual `D` via proper $SO(3)$ rotations (`det = +1`), solve in the canonical `D`-bottom frame, and unconjugate moves back to world Singmaster notation.

### 3D Rendering, Camera & Thermal Budgets
- **Zero-Idle Demand Rendering ([src/components/Scene.tsx](src/components/Scene.tsx), [src/perf/benchmarkBudget.ts](src/perf/benchmarkBudget.ts))**:
  - `Canvas` MUST stay `frameloop="demand"` with `dpr={[1, 1.5]}` and `frames={1}` on both `<Environment>` and `<ContactShadows>`.
  - Any new animation loop MUST call R3F `invalidate()` only while actively moving and stop calling it once settled. `renderBudget.test.ts` and `?bench=1` enforce `0` idle frames and `≤ 12,000` triangles.
  - Lighting uses `THREE.NeutralToneMapping` + symmetric neutral-white lightformers so bright Yellow/Orange/Red/White tiles stay distinguishable from any 360° angle (see [colorContrast.test.ts](src/core/colorContrast.test.ts)).
- **360° Quaternion Camera & View-Relative Keys ([src/components/CameraController.tsx](src/components/CameraController.tsx), [src/core/viewMapping.ts](src/core/viewMapping.ts))**:
  - Do not replace the quaternion camera with `OrbitControls` — spherical Euler controls gimbal-lock at the poles and prevent flipping the cube upside down.
  - Keyboard face moves are mapped through `cameraViewFaces` so `U`/`R`/`F` always match the viewer's current orientation, even upside down.
- **3D Move Guidance ([src/components/RubiksCube3D.tsx](src/components/RubiksCube3D.tsx), [src/components/turnGuidance.ts](src/components/turnGuidance.ts))**: Uses subtle outward slice unlatching + dual frosted-white curved ribbons (`radius = 2.24`). Avoid neon/opaque sticker overlays that wash out tile colors.

### Modular ML / RL Subsystem (`src/ml/`)
- **Strict Lazy Isolation (0 KB TF.js on Initial Load)**:
  - `MlLabWorkspace` is loaded via `React.lazy` in [src/App.tsx](src/App.tsx) only when opened.
  - `bootstrapMlSolvers()` ([src/ml/mlSolverAdapter.ts](src/ml/mlSolverAdapter.ts)) only reads `public/models/manifest.json` (~1 KB) + IndexedDB metadata on startup — never weight blobs or TF.js.
  - Keep Node/non-Worker fallbacks in `mlSolverAdapter.ts` behind dynamic `import()` so Vite splits `neuralModel`, `classicalModels`, `search`, and `@tensorflow/tfjs-*` out of the main bundle.
- **Modular TensorFlow.js Quirks ([src/ml/models/neuralModel.ts](src/ml/models/neuralModel.ts))**:
  - Layer constructors live on `tf.layers.layers.*` (`dense`, `add`, `layerNormalization`, etc.), while `input` and `model` are top-level on `tf.layers`.
  - Modular loss ops (`softmaxCrossEntropy`, `meanSquaredError`, `huberLoss`) do not attach `.asScalar()` — wrap with `core.mean(...) as TfCore.Scalar`.
  - `core.tidy()` rejects `null` returns from `optimizer.minimize()` — return `loss ?? core.scalar(0)`.
  - **Never use `.dataSync()`**: Always use async `await tensor.data()` (with `try/finally { tensor.dispose(); }`) to prevent WebGPU pipeline stalls and worker thread starvation.
- **Prediction Head Isolation ([src/ml/models/neuralModel.ts](src/ml/models/neuralModel.ts), [src/ml/search.ts](src/ml/search.ts))**:
  - `NeuralModel` intentionally attaches ONLY `predictPolicyBatch`/`predictQBatch` for `'policy'` models and ONLY `predictValueBatch` for `'value'` (ADI) models. `searchSolution` and eval calibration branch on method presence — exposing unused heads causes shape/NaN bugs.
- **Worker Macrotask Yielding ([src/ml/trainers/runTraining.ts](src/ml/trainers/runTraining.ts), [src/ml/workers/ml.worker.ts](src/ml/workers/ml.worker.ts))**:
  - Always `await setTimeout(r, yieldMs)` (even `0ms` in `turbo` mode) between training steps and inside `runEval()`. Without a macrotask yield, microtask-only loops starve `self.onmessage`, breaking **Pause** and **Stop** (guarded by [trainingControl.test.ts](src/ml/trainers/trainingControl.test.ts)).
  - Keep `evalSuite` spanning `1..config.maxScrambleDepth` (never cap at a fixed depth like 6) so Auto-Curriculum can advance all the way to `maxScrambleDepth`.
- **Offline Pretrained Weights CLI ([scripts/train-preset.mjs](scripts/train-preset.mjs))**: Uses Vite's `createServer({ server: { middlewareMode: true } }).ssrLoadModule('/src/ml/offlineTrainer.ts')` to execute TypeScript directly under Node 26 without extra runtime dependencies.

---

## 3. Source-of-Truth Directory Map

- `src/core/` — Cube state, unified `Uint8Array(54)` engine, Singmaster/human notation, 360° view mapping, skins, drills, URL sharing.
- `src/solvers/` — `SolverPlugin` contract, reactive `solverRegistry`, Kociemba worker, CFOP, Beginner LBL.
- `src/store/` — Zustand cube store (`useCubeStore.ts`) and `localStorage` persistence (`persistence.ts`).
- `src/components/` — 3D R3F scene, cubie/ribbon renderer, quaternion camera, `?bench=1` profiler (`PerfProbe.tsx`), HUD panels.
- `src/ml/` — Self-contained ML/RL subsystem: encodings (`features.ts`), PBRS rewards (`reward.ts`), search (`search.ts`), CART & TF.js models (`models/`), training loop (`trainers/`), Web Worker RPC (`workers/`), IndexedDB/bundle storage (`storage/`), Solver adapter (`mlSolverAdapter.ts`), and lazy UI (`components/`).
- `src/perf/` — Shared GPU & compute budgets (`benchmarkBudget.ts`) and regression suites (`performance.test.ts`, `renderBudget.test.ts`).
- `public/models/` & `scripts/train-preset.mjs` — Embedded static `.bin`/`.json` pretrained models and offline training CLI.

---

## 4. Commands

```bash
npm test            # Full Vitest suite (unit, solver, ML, and perf/GPU guardrails)
npm run bench       # Performance & render-budget tests only
npm run ml:train    # Regenerate embedded static weights in public/models/
npm run test:watch  # Watch mode for TDD loop
npm run build       # TypeScript check (tsc -b) + static build (dist/)
npm run dev         # Local dev server (append ?bench=1 for live WebGL profiler)
```
