# LLM Landscape & Local Hardware Simulator

Zero-dependency, offline-first local LLM hardware simulator and interactive **Unified Orthographic 3D/2D ViewCube** benchmark explorer. Compare open-weight, native 1.58-bit ternary, and closed frontier models across real multi-GPU VRAM, unified memory, DDR RAM, and NVMe `mmap` physics.

## Key Capabilities

- **Unified Orthographic ViewCube (3D + Faux-3D 2D Collapse):** Orbit Intelligence x Decode Speed x Memory Footprint in 60fps HiDPI canvas, snap flat to `XY` / `ZY` / `XZ` faces or tap `X` / `Y` / `Z` axes, inspect color-coded zero-axis spines and floor grids, and retain the collapsed 3rd dimension via node scale and luminance.
- **Heterogeneous Hardware Physics:** Models 1-to-N mixed GPUs (weighted harmonic-mean VRAM bandwidth + PCIe link limits), Apple Silicon / AMD Strix Halo unified memory, CPU-only DDR4/DDR5, and zero-swap `mmap` NVMe demand paging.
- **Exact KV Cache & Ternary 1.58-bit Math:** Supports GQA, SWA, MLA, CSA2, Hybrid-Mamba KV geometry (plus drag-and-drop Hugging Face `config.json` import) and native 1.58-bit ternary execution (`bitnet.cpp`, `I2_S`, `TL2`, `TQ1_0`, `TQ2_0`).
- **OS-Aware Hardware Auto-Detection:** Instant Layer-1 WebGPU/WebGL2 GPU matching plus Layer-2 Linux/Windows/macOS one-line probe commands for exact multi-GPU and RAM import.
- **3-Tier Ground Truth & TCO:** Distinguishes `MEASURED`, `INTERPOLATED`, and `PHYSICS` estimates, computes Local vs. Cloud API break-even months, and generates portable raw CLI commands across 9 inference engines.
- **Single-File Offline Portability:** Runs live on GitHub Pages with daily auto-sync (`scripts/sync_landscape.py`) and exports a zero-dependency standalone HTML build (`dist/llm_landscape_standalone.html`).

## Local Build & Verification

```bash
python3 scripts/build.py
python3 tests/verify_step2.py
python3 tests/verify_step3.py
python3 tests/verify_physics.py
```

Open `dist/llm_landscape_standalone.html` directly in any modern desktop or mobile browser.

## Daily Auto-Sync (Dry Run)

```bash
python3 scripts/sync_landscape.py --dry-run
```

## Contributing Empirical Benchmarks

Click any runnable model in the simulator, select **+ Calibrate / Submit**, click **Copy GitHub PR JSON**, and open a **Submit Empirical Calibration Anchor** issue or pull request against `data/db.json`.
