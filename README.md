# Neural Deformable Optimizer (NeDO) — MUSA

**NeDO-MUSA** is a native **Moore Threads MUSA** implementation and architecture-level optimization of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo), developed and benchmarked on a **Moore Threads MTT S4000 (48 GB)** GPU. On a single **MTT S4000**, **NeDO-MUSA** completes full **500,000-step** self-supervised training in **4h51m** (`34.99 ms/step` end-to-end, **6.03×** of an NVIDIA RTX 4090's `48m23s`) and runs all **15/15** official simulation examples in **4,099.5 s** (**13.42×** of Warm-JIT RTX 4090 `305.51 s`, **11.69×** of Cold-JIT RTX 4090 `350.80 s`, and up to **188×** faster than portable framework-only execution on the same MTT S4000) with **zero bad edges** and full CLI, YAML, and `.pt` checkpoint compatibility.

[Official NeDO Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

## What's Changed

| Component | Official ([zhojyu/nedo](https://github.com/zhojyu/nedo), NVIDIA CUDA) | Ours (NeDO-MUSA, Moore Threads MUSA) |
|---|---|---|
| Deep Learning Runtime | PyTorch 2.x (`cuda`) + `torch.compile` | PyTorch + `torch_musa` (`musa`, backward-compatible with `cuda`) |
| Neural Inference (`batch=1`) | Triton 4-stage fused GNN (`warpSize=32`) | `muBLAS` FP16 TensorCore GEMMs + six 384-thread (`3 × 128`-lane) `mcc -O3` C++ kernels (`nedo/nn/musa_fused.py`) |
| Spatial-Hash Collision (`Detector` / `BodyDAT`) | Triton grid + CUB radix sort + 1-row/warp narrowphase | Zero-CUB `MUSAGraph`-capturable 3-pass × 6-bit stable 18-bit radix sort + `8 × 16` sub-warp narrowphase + 8-byte `uint2` 10-bit quantized AABBs (`nedo/collision/musa_hash.py`) |
| Physical Energy, Tet Elasticity & Narrowphase CCD | NVIDIA Warp (`physical_energy` / `TetEnergy` / `DAT` / `cross_contact`) | Register-bounded (`__launch_bounds__(256, 2)`) zero-spill MUSA C++ kernels: 128-bit `uint4` (`0.122 mm` 16-bit AABB) shared-memory compaction + fused cloth/body/tet elasticity + hardware `int32` `atomicMin` TOI `DAT` narrowphase + bipartite `cross_contact` (`nedo/collision/musa_cull.py`) |
| Body BVH Queries | NVIDIA Warp (`cuda`) | [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) (`v1.12.0`) with same-stream per-step BVH refit |
| Multi-Step Graph Capture | CUDA conditional `WHILE` / `IF` graphs | Hardware conditional `MUSAGraph` (`WHILE` / `IF` nodes) + `retire_musa_graph` lifecycle management (`nedo/solver/graph.py`) |
| Training Forward / Backward (`TrainingBatch`) | `torch.compile` + `F.embedding_bag` + `index_add` + `nn.Linear` | Bucketed `MUSAGraph` + zero-atomic `int32` symmetric CSR `neighbor_mean` + single-CTA segment feature/norm fusion + 64/128-way Split-K `Linear` `dW` + `segment_reduce` (`nedo/nn/musa_csr.py`) |
| Training Energy & Optimizers | Warp trajectory batch + compiled `Muon` / fused `AdamW` | 2-pass AABB-culled `BatchedEnergy` + `MUSAGraph`-captured 3D-batched Newton-Schulz `Muon` & `AdamW` (`nedo/train/`) |

## Benchmarks

**Testbed — Ours (MUSA):** Single exclusive **Moore Threads MTT S4000** (48 GB, `mp_22`, `warpSize = 128`, Driver & MUSA Toolkit `5.2.0`, Python `3.10`, `torch 2.11.0` + `torch_musa 2.11.0`, `warp-musa 1.12.0`). **Official Reference (CUDA):** Single exclusive **NVIDIA GeForce RTX 4090** (24 GB, `zhojyu/nedo` `main@8124a20`, Warm-JIT; identical baseline to [`baiiXin/nedo-jittor`](https://github.com/baiiXin/nedo-jittor)).

### 1. Submodule Golden Parity & Full 500,000-Step Self-Supervised Training

| Submodule / Training Benchmark | Official RTX 4090 (24 GB) | Ours MTT S4000 (48 GB) | Parity / Ratio vs. Official | Status |
|---|---:|---:|---|---|
| **Submodule Exact Golden Parity** (`musa_fused`, `musa_hash`, `musa_cull`) | Reference Golden | **`168×`** GNN, **`7.9×`** Hash, **`2.55×`** DAT | VT/EE `symdiff = 0`; GNN `1.06e-5`; Energy `7.26e-7`; DAT `5.13e-6 m` | PASS |
| **500k Self-Supervised Training** (`train.yaml`, `batch_size = 8`) | **`48m 23s`** (`5.67 ms/step`) | **`4h 51m 34s`** (`34.99 ms/step` mean, `27.8–33.5 ms` steady) | **`6.03×`** of RTX 4090; single self-trained `weights_500000.pt` passes **15/15** scenes (`0` bad edges) | PASS |

### 2. All 15 Official Examples — Performance & Physical Accuracy

MTT S4000 columns report the single MUSA self-trained checkpoint (`weights_500000.pt`; official pretrained checkpoints run even slightly faster at **`4,099.5 s` / `13.42×`** total across all 15 scenes):

| Suite / Example | Steps | Official RTX 4090 Sim (s) | Ours MTT S4000 Sim (s) | MTT S4000 Steady (ms/step) | MTT S4000 Steps/s | Ratio vs. Warm RTX 4090 | Official `edge_p99` | Ours `edge_p99` | `\|Δp99\|` | Bad Edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Fast-12` Subtotal / Mean** | **38,353** | **70.71** | **954.77** | **—** | **40.2** | **13.50×** | **1.2091** | **1.2138** | **0.0076** | **0** |
| **`Heavy-3` Subtotal / Mean** | **24,952** | **234.80** | **3,282.37** | **—** | **7.6** | **13.98×** | **1.1866** | **1.1699** | **0.0192** | **0** |
| **`All-15` Total / Mean** | **63,305** | **305.51** | **4,237.14** | **—** | **14.9** | **13.87×** | **1.2046** | **1.2050** | **0.0100** | **0** |
| `two-layers` | 4,040 | 8.24 | 118.44 | 29.32 | 34.1 | 14.37× | 1.2120 | 1.2550 | 0.0430 | 0 |
| `jump` | 2,890 | 4.05 | 47.16 | 16.27 | 61.3 | 11.64× | 1.1232 | 1.1271 | 0.0039 | 0 |
| `ballet` | 3,870 | 10.35 | 136.41 | 35.32 | 28.4 | 13.18× | 1.1264 | 1.1494 | 0.0230 | 0 |
| `sphere` | 1,800 | 5.74 | 86.53 | 48.21 | 20.8 | 15.07× | 1.0650 | 1.0644 | 0.0006 | 0 |
| `twist` | 10,801 | 13.89 | 147.79 | 13.66 | 73.1 | 10.64× | 1.7944 | 1.7859 | 0.0085 | 0 |
| `franka` | 10,140 | 8.94 | 173.96 | 17.13 | 58.3 | 19.46× | 1.0382 | 1.0336 | 0.0046 | 0 |
| `rumba` | 1,452 | 3.05 | 40.93 | 28.00 | 35.5 | 13.42× | 1.1449 | 1.1417 | 0.0032 | 0 |
| `squishy-ball` | 1,200 | 11.30 | 175.37 | 146.92 | 6.8 | 15.52× | 1.0985 | 1.1030 | 0.0045 | 0 |
| `teapot-random` | 1,200 | 2.47 | 21.82 | 17.94 | 55.0 | 8.83× | 1.0002 | 1.0000 | 0.0002 | 0 |
| `teapot-flat` | 480 | 1.07 | 1.96 | 3.68 | 244.9 | **1.83×** | 1.0001 | 1.0000 | 0.0001 | 0 |
| `beam-mass-ratio` | 240 | 0.80 | 2.20 | 8.88 | 109.1 | **2.75×** | 1.0222 | 1.0222 | 0.0000 | 0 |
| `beam-stiffness-ratio` | 240 | 0.81 | 2.20 | 8.84 | 109.1 | **2.72×** | 1.8839 | 1.8837 | 0.0002 | 0 |
| `basketball` *(Heavy)* | 12,260 | 86.41 | 1,350.57 | 110.45 | 9.1 | 15.63× | 1.1203 | 1.0884 | 0.0319 | 0 |
| `breakdancing` *(Heavy)* | 11,240 | 50.47 | 793.02 | 70.60 | 14.2 | 15.71× | 1.3377 | 1.3157 | 0.0220 | 0 |
| `kick` *(Heavy)* | 1,452 | 97.92 | 1,138.78 | 789.94 | 1.3 | 11.63× | 1.1017 | 1.1055 | 0.0038 | 0 |

*Metrics:* `edge_p99` is the final-frame 99th-percentile edge stretch ratio; `Bad Edges` counts final-frame edges exceeding `4×` rest length (`0` across all 15 scenes, `0` dropped VT/EE contact pairs, `0` inverted tetrahedra). Against Cold-JIT Official RTX 4090 (`350.80 s`), `All-15` ratio is **`11.69×`–`12.08×`**.

### 3. Reproduce Benchmarks & Community Contributions

The unified two-layer verification suite is included under [`benchmarks/`](./benchmarks):

```bash
# Layer 1: zero-dataset 4-submodule exact Golden check (Collision, Gradients, Network, DAT)
python benchmarks/verify_submodules.py

# Layer 2: 15-example (Fast-12 + Heavy-3) rollout benchmark & 4x4 final-frame visual audit PNG
python benchmarks/run_benchmark.py --suite all15 --weights checkpoints/2026-12-05.pt --render-audit
```

Community contributions and MUSA kernel optimizations are warmly welcome! Please run `benchmarks/verify_submodules.py` and `benchmarks/run_benchmark.py` to check numerical accuracy and performance before submitting a Pull Request; issues and PRs proposing improvements to the benchmark suite itself are also welcome.

## Quick Start

### Installation

Requires Linux with a Moore Threads GPU, MUSA Toolkit (`>= 5.2`), `torch_musa`, and [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa):

```bash
git clone https://github.com/baiiXin/nedo-musa.git
cd nedo-musa
python -m pip install numpy scipy PyYAML trimesh smplx
python -m pip install pyvista imageio-ffmpeg matplotlib  # optional, for video & audit rendering
```

On first launch, the MUSA C++ extensions (`musa_fused.py`, `musa_csr.py`, `musa_hash.py`, `musa_cull.py`) compile automatically via `mcc -O3` for the active MUSA architecture and cache under `~/.cache/nedo_musa_ext/`.

### Run Examples & Training

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack `nedo-examples/` next to `nedo-musa/`:

```bash
# Single example + preview video (use checkpoints/2026-12-05.pt for kick.yaml or MUSA self-trained weights)
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-08.pt --output outputs/basketball
python render.py outputs/basketball

# Export rollout to an animated Blender scene
blender -b -P render_blender.py -- outputs/basketball

# Self-supervised 500k training (place unpacked datasets/ next to nedo-musa/, see upstream NeDO layout)
python prepare_data.py --config train.yaml
python train.py --config train.yaml --output outputs/train
```

## Compatibility & Limitations

- **Full Feature Parity (Synced to Upstream `8124a20`):** Supports cloth simulation, self-collision (`DAT`), body BVH contact, multi-panel stitches & attachments (`StitchEnergy`), coupled body-cloth CCD (`JointBody` / `BodyDAT`), volumetric Neo-Hookean tetrahedra (`TetEnergy` / `SurfaceDetector`), `prepare_data.py`, `train.py` (`--resume`), `render.py`, and `render_blender.py`, while remaining backward-compatible with NVIDIA CUDA GPUs.
- **MUSA Warp-128 & Graph Lifecycle Specifics:** Custom C++ kernels target `mp_22` 128-lane warps with `__launch_bounds__(256, 2)` register caps and hardware `int32` `atomicMin` TOI reductions, pinning `TORCH_MUSA_ARCH_LIST` to the active GPU (`NEDO_MUSA_MULTIARCH=1` for multi-arch builds). Conditional `MUSAGraph` objects are retained via `retire_musa_graph` until process exit to avoid a MUSA 5.2 driver teardown segfault.

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton); MUSA Warp support is provided by [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) and [`MooreThreads/mujoco_warp_musa`](https://github.com/MooreThreads/mujoco_warp_musa). Scene and training datasets originate from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title  = {{Neural Deformable Optimizer}},
  year   = {2026},
  url    = {https://zhoujingyu.com/nedo.pdf}
}
```

## License

Source code is licensed under the [Apache License 2.0](LICENSE). Example assets and third-party training datasets remain subject to their respective upstream licenses and non-commercial research terms (e.g., SMPL, HOOD, ContourCraft, VTO-Dataset).
