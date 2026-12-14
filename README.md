# NeDO-MUSA

**NeDO-MUSA** is a native **Moore Threads MUSA** implementation of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) for MTT S4000 / S5000 GPUs. It replaces CUDA/Triton-specific bottlenecks with `muBLAS` FP16 TensorCore GEMMs, register-bounded `mcc -O3` 128-lane warp C++ extensions, and hardware conditional `MUSAGraph` execution while preserving full CLI, YAML configuration, and `.pt` checkpoint drop-in compatibility—completing all 15 official examples within **7.5×** of an NVIDIA RTX 4090 (**~7.1×** across the 14 standard scenes, up to **188×** faster than framework-only portable execution on the same MTT S4000) with zero bad edges, and completing full **500,000-step** self-supervised training on a single MTT S4000 in **4h51m** (**34.99 ms/step** end-to-end; **15/15** official examples including `kick` pass with zero bad edges on the resulting self-trained `weights_500000.pt`).

[Official NeDO Repo](https://github.com/zhojyu/nedo) | [Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

## What's Changed

| Component | Original ([zhojyu/nedo](https://github.com/zhojyu/nedo)) | Ours (NeDO-MUSA `main`) |
|---|---|---|
| Deep Learning Runtime | PyTorch 2.x (`cuda`) + `torch.compile` | PyTorch + `torch_musa` (`musa`, backward-compatible with `cuda`) |
| Neural Inference (`batch=1`) | Triton 4-stage fused GNN (`warpSize=32`) | `muBLAS` FP16 TensorCore GEMMs + six 384-thread (`3 × 128`-lane) `mcc -O3` C++ kernels (`168×` faster, `nedo/nn/musa_fused.py`) |
| Spatial-Hash Collision (`Detector` / `BodyDAT`) | Triton grid + CUB radix sort + 1-row/warp narrowphase | Zero-CUB `MUSAGraph`-capturable 3-pass × 6-bit stable 18-bit radix sort + `8 × 16` sub-warp narrowphase + 8-byte `uint2` 10-bit quantized AABBs (`nedo/collision/musa_hash.py`) |
| Physical Energy, Tet Elasticity & Narrowphase CCD | NVIDIA Warp (`physical_energy` / `TetEnergy` / `DAT` / `cross_contact`) | Register-bounded (`__launch_bounds__(256, 2)`) zero-spill MUSA C++ kernels: 128-bit `uint4` (`0.122 mm` 16-bit AABB) shared-memory compaction + fused cloth/body/tet elasticity + hardware `int32` `atomicMin` TOI `DAT` narrowphase (`2.55×` faster) + bipartite `cross_contact` (`nedo/collision/musa_cull.py`) |
| Body BVH Queries | NVIDIA Warp (`cuda`) | [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) (`v1.12.0`) with same-stream per-step BVH refit |
| Multi-Step Graph Capture | CUDA conditional `WHILE` / `IF` graphs | Hardware conditional `MUSAGraph` (`WHILE` / `IF` nodes) + `retire_musa_graph` lifecycle management (`nedo/solver/graph.py`) |
| Training Forward / Backward (`TrainingBatch`) | `torch.compile` + `F.embedding_bag` + `index_add` + `nn.Linear` | Bucketed `MUSAGraph` + zero-atomic `int32` symmetric CSR `neighbor_mean` + single-CTA segment feature/norm fusion + 64/128-way Split-K `Linear` `dW` + `segment_reduce` (`nedo/nn/musa_csr.py`) |
| Training Energy & Optimizers | Unculled Warp trajectory batch + compiled `Muon` / fused `AdamW` | 2-pass AABB-culled `BatchedEnergy` + `MUSAGraph`-captured 3D-batched Newton-Schulz `Muon` & `AdamW` (`~7×` faster, `nedo/train/`) |

## Benchmarks

**Testbed (Ours):** Single Moore Threads MTT S4000 (48 GB, `mp_22`, `warpSize = 128`, Driver & MUSA Toolkit `5.2.0`, Python `3.10`, `torch 2.11.0` + `torch_musa 2.11.0`, `warp-musa 1.12.0`). **Reference Baseline (Original):** Single NVIDIA GeForce RTX 4090 (24 GB, `zhojyu/nedo` `main@8124a20`). All inference timings report pure simulation time (`result.json["seconds"]`).

### 1. Core Submodule Exact Parity & Kernel Speedups on MTT S4000

| Submodule | MUSA Optimization vs. Baseline on MTT S4000 | Error vs. Reference Golden | Status |
|---|---|---|---|
| **Inference GNN (`musa_fused.py`)** | `198.6 ms → 1.18 ms/iter` on 21k-vertex `basketball` (**`168×` speedup**) | Output `max_err = 1.06e-5`; `MUSAGraph` vs. eager `0.0` | PASS |
| **Spatial Hash (`musa_hash.py`)** | `34.78 ms → 4.41 ms/call` full `GridQuery.run()` on `basketball` (**`7.9×` speedup**) | Radix sort `mismatches = 0`; VT/EE contact set `symdiff = 0` | PASS |
| **Energy, Tet & DAT Narrowphase (`musa_cull.py`)** | Zero-spill `DAT.project` (`10.31 → 4.04 ms/call`, **`2.55×`**), `Energy.gradient` (`1.41 ms`, **`1.22×`**), `TetEnergy` (**`1.18×`**), `cross_contact` (**`1.35×`**) | `DAT` `pos_max_err = 5.13e-6 m`; `Energy` `rel_err = 7.26e-7`; `Tet` `rel_err = 4.79e-6` | PASS |
| **500k Self-Supervised Training (`musa_csr.py` + Split-K)** | `221.5 ms → 34.99 ms/step` all-in over **500,000 steps (`4h51m34s`)** on `train.yaml` `batch_size=8` (**`6.3×`–`7.9×` speedup**) | CSR fwd `1.67e-12` / bwd `1.75e-7`; loss `9.69e-8`; **15/15** examples pass (`bad = 0.0`) on self-trained `weights_500000.pt` | PASS |

### 2. All 15 Official Examples — Performance & Physical Accuracy

| Suite / Example | Steps | RTX 4090 Sim (s) | MTT S4000 Sim (s) | MTT S4000 Steady (ms/step) | MTT S4000 Steps/s | Ratio vs. RTX 4090 | Official `edge_p99` | Ours `edge_p99` | `\|Δp99\|` | Bad Edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **14-Case Subtotal (excl. `kick`)** | **61,853** | **428.99** | **3,076.40** | **—** | **20.1** | **7.17×** | **—** | **—** | **0.0133** | **0** |
| **All-15 Total** | **63,305** | **543.86** | **4,121.97** | **—** | **15.4** | **7.58×** | **—** | **—** | **0.0125** | **0** |
| `two-layers` | 4,040 | 11.71 | 115.90 | 28.69 | 34.9 | 9.90× | 1.2417 | 1.1415 | 0.1002 | 0 |
| `jump` | 2,890 | 16.52 | 46.87 | 16.17 | 61.7 | 2.84× | 1.1262 | 1.1173 | 0.0089 | 0 |
| `ballet` | 3,870 | 20.38 | 129.97 | 33.63 | 29.8 | 6.38× | 1.1403 | 1.1320 | 0.0083 | 0 |
| `sphere` | 1,800 | 10.65 | 92.12 | 51.59 | 19.5 | 8.65× | 1.0635 | 1.0629 | 0.0006 | 0 |
| `twist` | 10,801 | 21.36 | 146.94 | 13.58 | 73.5 | 6.88× | 1.7902 | 1.7788 | 0.0114 | 0 |
| `franka` | 10,140 | 19.82 | 173.52 | 17.09 | 58.4 | 8.75× | 1.0397 | 1.0280 | 0.0117 | 0 |
| `rumba` | 1,452 | 5.55 | 41.37 | 28.31 | 35.1 | 7.45× | 1.1422 | 1.1393 | 0.0029 | 0 |
| `squishy-ball` | 1,200 | 13.76 | 181.42 | 152.02 | 6.6 | 13.18× | 1.1026 | 1.1028 | 0.0002 | 0 |
| `teapot-random` | 1,200 | 2.62 | 22.29 | 18.35 | 53.8 | 8.51× | 1.0001 | 1.0000 | 0.0001 | 0 |
| `teapot-flat` | 480 | 5.23 | 2.01 | 3.75 | 238.8 | **0.38×** | 1.0000 | 1.0000 | 0.0000 | 0 |
| `beam-mass-ratio` | 240 | 1.13 | 2.23 | 8.96 | 107.6 | 1.97× | 1.0222 | 1.0222 | 0.0000 | 0 |
| `beam-stiffness-ratio` | 240 | 0.79 | 2.21 | 8.88 | 108.6 | 2.80× | 1.8841 | 1.8816 | 0.0025 | 0 |
| `basketball` *(Heavy)* | 12,260 | 238.13 | 1,360.54 | 111.12 | 9.0 | 5.71× | 1.1273 | 1.1266 | 0.0007 | 0 |
| `breakdancing` *(Heavy)* | 11,240 | 61.32 | 759.03 | 67.57 | 14.8 | 12.38× | 1.3317 | 1.3714 | 0.0397 | 0 |
| `kick` *(Heavy, `2026-12-05.pt`)* | 1,452 | 114.87 | 1,045.57 | 724.38 | 1.4 | 9.10× | 1.1001 | 1.1013 | 0.0012 | 0 |

*Notes:* Standard scenes use `checkpoints/2026-12-08.pt` (`adaptive` initialization); `kick` (`JointBody`) uses `checkpoints/2026-12-05.pt` on both GPUs (`|Δp99|` mean across 14/15 rows; `Bad Edges` = edges exceeding `4×` rest length = `0` on all 15 scenes). With the latest register-bounded `musa_cull.py` narrowphase & `TetEnergy` fusion, `sphere`, `squishy-ball`, `rumba`, `teapot-random`, and `basketball` accelerate further to `86.53 s`, `175.37 s`, `40.93 s`, `21.82 s`, and `1,350.57 s`, respectively. Self-supervised 500,000-step training on a single MTT S4000 (`4h51m34s`, `weights_500000.pt`) passes all **15/15** examples—including `kick` (`p99 = 1.1055`) and `basketball` (`p99 = 1.0884`)—from a single unified checkpoint with `0` bad edges.

## Quick Start

### Installation

Requires Linux with a Moore Threads GPU, MUSA Toolkit (`>= 5.2`), `torch_musa`, and [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa):

```bash
git clone https://github.com/baiiXin/nedo-musa.git
cd nedo-musa
python -m pip install numpy scipy PyYAML trimesh smplx
python -m pip install pyvista imageio-ffmpeg  # optional, for preview video rendering
```

On first launch, the MUSA C++ extensions (`musa_fused.py`, `musa_csr.py`, `musa_hash.py`, `musa_cull.py`) compile automatically via `mcc -O3` and cache by SHA-256 digest under `~/.cache/nedo_musa_ext/`.

### Run Examples & Training

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack `nedo-examples/` next to `nedo-musa/`:

```bash
# Single example + preview video (use checkpoints/2026-12-05.pt for kick.yaml)
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-08.pt --output outputs/basketball
python render.py outputs/basketball

# Export rollout to an animated Blender scene
blender -b -P render_blender.py -- outputs/basketball

# Self-supervised training (place unpacked datasets/ next to nedo-musa/, see upstream NeDO data layout)
python prepare_data.py --config train.yaml
python train.py --config train.yaml --output outputs/train
python train.py --config train.yaml --output outputs/train --resume outputs/train/checkpoint.pt
```

## Compatibility & Limitations

- **Full Feature Parity:** Supports 100% of upstream NeDO features—cloth simulation, self-collision (`DAT`), body BVH contact, multi-panel stitches & attachments (`StitchEnergy`), coupled body-cloth CCD (`JointBody` / `BodyDAT`), volumetric Neo-Hookean tetrahedra (`TetEnergy` / `SurfaceDetector`), `prepare_data.py`, `train.py` (`--resume`), `render.py`, and `render_blender.py`, while remaining backward-compatible with NVIDIA CUDA GPUs.
- **MUSA Warp-128, Single-Arch JIT & Graph Lifecycle Specifics:** Custom C++ kernels in `nedo/nn/` and `nedo/collision/` target `mp_22` 128-lane warps with `__launch_bounds__(256, 2)` register caps and hardware `int32` `atomicMin` TOI reductions, pinning `TORCH_MUSA_ARCH_LIST` to the active GPU architecture (`NEDO_MUSA_MULTIARCH=1` to build multi-arch binaries). Conditional `MUSAGraph` objects are retained via `retire_musa_graph` until process exit to avoid a MUSA 5.2 driver teardown segfault on conditional graph destruction.

## Acknowledgements

- Original paper and implementation: **Neural Deformable Optimizer** ([zhojyu/nedo](https://github.com/zhojyu/nedo)) by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, and Anka He Chen† ([Paper](https://zhoujingyu.com/nedo.pdf)).
- Divide and Truncate (DAT) in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton); MUSA Warp support is provided by [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) and [`MooreThreads/mujoco_warp_musa`](https://github.com/MooreThreads/mujoco_warp_musa).
- Scene assets and training datasets originate from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and [SMPL](https://smpl.is.tue.mpg.de).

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
