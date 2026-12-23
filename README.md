# Cubex — 3D Rubik's Cube Visualizer, Solver & ML Lab

A 100% client-side, statically hostable 3D Rubik's Cube studio, step-by-step learning tool, and in-browser Machine Learning / Reinforcement Learning lab built with **React 19**, **TypeScript 7**, **Vite 8**, **Three.js / React Three Fiber**, **Tailwind CSS 4**, **Zustand**, and modular **TensorFlow.js**.

---

## Highlights

- **3D Studio Cube & 360° Free-Look**: Matte-obsidian, stickerless, and frosted skins + Okabe-Ito colorblind symbols ([skins.ts](src/core/skins.ts)), neutral studio lighting that keeps tile hues distinct from every angle ([Scene.tsx](src/components/Scene.tsx)), and a gimbal-free quaternion camera you can orbit 360° or flip upside down ([CameraController.tsx](src/components/CameraController.tsx)).
- **Intuitive Controls & Utilities**:
  - **Left-drag** any sticker to turn its slice from any angle; **Right-drag** or arrow keys to orbit; scroll to zoom.
  - **View-relative keyboard shortcuts** (press `?` in-app for the interactive cheat sheet; source in [keymap.ts](src/hooks/keymap.ts)).
  - **Exact-depth Scramble dropdown** (`1–40` moves from solved) for testing low-depth ML models or standard WCA 20-move scrambles.
  - **2D Unfolded Net mini-map**, undo/redo move history, `localStorage` session persistence, and **shareable static URLs** (`#c=...` / `#alg=...`, [shareUrl.ts](src/core/shareUrl.ts)).
- **Pluggable Solvers & Guided Learning**:
  - Switch engines live in the Solver dropdown: **Kociemba Two-Phase** (~18–22 moves, Web Worker), **CFOP 2-Look**, **Beginner Layer-by-Layer**, **4 embedded pretrained ML models**, and **any model you train**.
  - **Spoiler-free Hints (`H`)**, tactile slice unlatching + curved 3D turn ribbons, **Focus Move (`G`)**, **E2E Play / Pause / Replay** with `0.5×–4×` speed and manual interruption, plus **Stage Drills & Algorithm Runner** ([drills.ts](src/core/drills.ts)).
- **In-Browser ML & RL Training Lab (`ML Lab`)**:
  - Train **Neural Networks** (`ResNet-MLP`, `MLP`, `Cubie-Attention` on WebGPU → WebGL → CPU) or **Classical Non-NN Models** (`Random Forest`, `ExtraTrees`, `GBDT`, `Linear` via zero-dependency TypedArray CART) off the main thread in a dedicated Web Worker.
  - Choose training paradigms (**EfficientCube**, **DeepCubeA ADI**, **Double DQN**, **Imitation Learning**), tailor the **Reward Function** (PBRS default + presets + custom sliders + live transition preview), tune **Auto-Curriculum**, and watch live Loss, Held-Out Solve Rate by Depth, Value Calibration, and Feature Importance charts.
  - Test checkpoints directly on the 3D cube (**Test 3D** / **Demo d≤N**), persist models to **IndexedDB**, or export/import portable `.cubex-model.bin` files — saved models appear automatically in the main Solver dropdown.
- **Thermal-Friendly Performance**: Renders on demand (`0` idle frames when stationary), caps DPR at `1.5`, keeps cube geometry under `12,000` triangles, and lazy-loads the entire ML Lab & TensorFlow.js stack so initial page load pays zero ML overhead.

---

## Quick Start

Requires **Node.js 26 LTS** (`>=26.0.0`, see [.nvmrc](.nvmrc)).

```bash
npm install
npm run dev          # Local dev server at http://localhost:5173
                     # Append ?bench=1 to run the live WebGL idle/active profiler
```

### Common Commands

```bash
npm test             # Full Vitest suite (unit, integration, ML, and perf guardrails)
npm run bench        # Performance & GPU render-budget regression benchmarks
npm run ml:train     # Offline Node CLI to re-train & regenerate public/models/*
npm run build        # TypeScript check (tsc -b) + static bundle in dist/
npm run preview      # Preview the static production build locally
```

---

## Project Map (Sources of Truth)

| Area | Source of Truth |
| :--- | :--- |
| Cube state, Singmaster moves, & unified fast `Uint8Array(54)` engine | [src/core/cubeEngine.ts](src/core/cubeEngine.ts) |
| View-relative 360° move mapping & keymaps | [src/core/viewMapping.ts](src/core/viewMapping.ts), [src/hooks/keymap.ts](src/hooks/keymap.ts) |
| Pluggable `SolverPlugin` interface & reactive registry | [src/solvers/types.ts](src/solvers/types.ts), [src/solvers/registry.ts](src/solvers/registry.ts) |
| Classic solvers (Kociemba, CFOP, Beginner) | [src/solvers/](src/solvers/) |
| App state, animation queue, playback, & `localStorage` persistence | [src/store/useCubeStore.ts](src/store/useCubeStore.ts), [src/store/persistence.ts](src/store/persistence.ts) |
| 3D scene, lighting, tactile move guidance, & quaternion camera | [src/components/Scene.tsx](src/components/Scene.tsx), [src/components/RubiksCube3D.tsx](src/components/RubiksCube3D.tsx) |
| ML core (encodings, PBRS rewards, curriculum env, batched search) | [src/ml/features.ts](src/ml/features.ts), [src/ml/reward.ts](src/ml/reward.ts), [src/ml/search.ts](src/ml/search.ts) |
| ML models (TypedArray CART trees & modular TF.js neural nets) | [src/ml/models/classicalModels.ts](src/ml/models/classicalModels.ts), [src/ml/models/neuralModel.ts](src/ml/models/neuralModel.ts) |
| ML training loop, Web Worker, IndexedDB store, & Solver adapter | [src/ml/trainers/runTraining.ts](src/ml/trainers/runTraining.ts), [src/ml/workers/ml.worker.ts](src/ml/workers/ml.worker.ts), [src/ml/mlSolverAdapter.ts](src/ml/mlSolverAdapter.ts) |
| Embedded static pretrained weights & offline training CLI | [public/models/manifest.json](public/models/manifest.json), [scripts/train-preset.mjs](scripts/train-preset.mjs) |
| Render & compute latency budgets | [src/perf/benchmarkBudget.ts](src/perf/benchmarkBudget.ts) |

---

## Extending Cubex

- **Add a Classic Solver**: Implement `SolverPlugin` ([src/solvers/types.ts](src/solvers/types.ts)) and register it in [src/solvers/index.ts](src/solvers/index.ts) — it automatically appears in the Solver dropdown, Hints, and E2E playback.
- **Regenerate Pretrained ML Weights**: Tune presets in [src/ml/offlineTrainer.ts](src/ml/offlineTrainer.ts) and run `npm run ml:train` to update `public/models/` (automatically bundled into `dist/models/` on `npm run build`).
- **Deploy Statically**: `npm run build` produces a self-contained static site in `dist/` (`base: './'`) with zero external runtime fetches — deploy directly to GitHub Pages, Cloudflare Pages, Netlify, or S3.

For contributor/agent engineering rules, architectural invariants, and non-obvious gotchas, see [AGENTS.md](AGENTS.md).
