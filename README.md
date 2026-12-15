# NeDO-MUSA

**NeDO-MUSA** is a native **Moore Threads MUSA** implementation and architecture-level optimization of [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo), developed and benchmarked on a **Moore Threads MTT S4000 (48 GB)** GPU. Compared against the official implementation on an **NVIDIA GeForce RTX 4090 (24 GB)**, **NeDO-MUSA** on a single **MTT S4000** keeps self-supervised training within **4.2×** (`34.99 ms/step` end-to-end across 500,000 steps in **4h51m**, `27.8–33.5 ms/step` steady-state vs. `8.39 ms/step` on RTX 4090) and full 15-scene simulation inference within **7.8×** (**7.2×** across the 14 standard scenes), matching official physical accuracy with **zero bad edges** across all 15 examples while preserving full CLI, YAML configuration, and `.pt` checkpoint compatibility.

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

- **Ours (MUSA):** Single **Moore Threads MTT S4000** (48 GB, `mp_22`, `warpSize = 128`, Driver & MUSA Toolkit `5.2.0`, Python `3.10`, `torch 2.11.0` + `torch_musa 2.11.0`, `warp-musa 1.12.0`).
- **Official (CUDA):** Single **NVIDIA GeForce RTX 4090** (24 GB, `zhojyu/nedo` `main@8124a20`).

### 1. Self-Supervised Training (`train.yaml`, 500,000 Steps, `batch_size = 8`)

| Metric | Official (NVIDIA RTX 4090) | Ours (Moore Threads MTT S4000) | Ratio vs. RTX 4090 |
|---|---:|---:|---:|
| Steady-State Step Latency | `8.39 ms/step` | `27.8–33.5 ms/step` | **`3.31×–3.99×`** |
| 500k End-to-End Mean (incl. resets & checkpoints) | `~8.8 ms/step` (`~1h13m`) | `34.99 ms/step` (`4h51m34s`) | **`~4.0×` (`4.17×` vs. steady)** |
| Trained Checkpoint Evaluation (All 15 Examples) | `15 / 15` pass (`0` bad edges) | `15 / 15` pass (`0` bad edges, mean `\|Δp99\| = 0.0064`) | Full quality parity |

### 2. Simulation Inference Across All 15 Official Examples

| Suite / Example | Steps | Official RTX 4090 Sim (s) | Ours MTT S4000 Sim (s) | MTT S4000 Steady (ms/step) | MTT S4000 Steps/s | Ratio vs. RTX 4090 | Official `edge_p99` | Ours `edge_p99` | `\|Δp99\|` | Bad Edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **14-Case Subtotal (excl. `kick`)** | **61,853** | **428.97** | **3,098.36** | **—** | **20.0** | **7.22×** | **—** | **—** | **0.0065** | **0** |
| **All-15 Total** | **63,305** | **543.84** | **4,237.14** | **—** | **14.9** | **7.79×** | **—** | **—** | **0.0064** | **0** |
| `two-layers` | 4,040 | 11.71 | 118.44 | 29.32 | 34.1 | 10.11× | 1.2417 | 1.2550 | 0.0133 | 0 |
| `jump` | 2,890 | 16.52 | 47.16 | 16.27 | 61.3 | 2.85× | 1.1262 | 1.1271 | 0.0009 | 0 |
| `ballet` | 3,870 | 20.38 | 136.41 | 35.32 | 28.4 | 6.69× | 1.1403 | 1.1494 | 0.0091 | 0 |
| `sphere` | 1,800 | 10.65 | 86.53 | 48.21 | 20.8 | 8.12× | 1.0635 | 1.0644 | 0.0009 | 0 |
| `twist` | 10,801 | 21.36 | 147.79 | 13.66 | 73.1 | 6.92× | 1.7902 | 1.7859 | 0.0043 | 0 |
| `franka` | 10,140 | 19.82 | 173.96 | 17.13 | 58.3 | 8.78× | 1.0397 | 1.0336 | 0.0061 | 0 |
| `rumba` | 1,452 | 5.55 | 40.93 | 28.00 | 35.5 | 7.38× | 1.1422 | 1.1417 | 0.0005 | 0 |
| `squishy-ball` | 1,200 | 13.76 | 175.37 | 146.92 | 6.8 | 12.74× | 1.1026 | 1.1030 | 0.0004 | 0 |
| `teapot-random` | 1,200 | 2.62 | 21.82 | 17.94 | 55.0 | 8.33× | 1.0001 | 1.0000 | 0.0001 | 0 |
| `teapot-flat` | 480 | 5.23 | 1.96 | 3.68 | 244.6 | **0.38×** | 1.0000 | 1.0000 | 0.0000 | 0 |
| `beam-mass-ratio` | 240 | 1.13 | 2.20 | 8.88 | 108.9 | 1.95× | 1.0222 | 1.0222 | 0.0000 | 0 |
| `beam-stiffness-ratio` | 240 | 0.79 | 2.20 | 8.84 | 109.3 | 2.78× | 1.8841 | 1.8837 | 0.0004 | 0 |
| `basketball` *(Heavy)* | 12,260 | 238.13 | 1,350.57 | 110.45 | 9.1 | 5.67× | 1.1273 | 1.0884 | 0.0389 | 0 |
| `breakdancing` *(Heavy)* | 11,240 | 61.32 | 793.02 | 70.60 | 14.2 | 12.93× | 1.3317 | 1.3157 | 0.0160 | 0 |
| `kick` *(Heavy)* | 1,452 | 114.87 | 1,138.78 | 789.94 | 1.3 | 9.91× | 1.1001 | 1.1055 | 0.0054 | 0 |

*Notes:* Simulation timings report pure solver time (`result.json["seconds"]`). All 15 MTT S4000 runs use the single unified MUSA self-trained 500k checkpoint (`weights_500000.pt`); upstream pretrained checkpoints (`checkpoints/2026-12-08.pt`, `2026-12-05.pt` for `kick`) are also supported out of the box. `|Δp99|` denotes the absolute difference in 99th-percentile edge stretch ratio against official NeDO (`mean` across 14/15 rows); `Bad Edges` counts edges exceeding `4×` rest length (`0` on all 15 scenes).

## Quick Start

### Installation

Requires Linux with a Moore Threads GPU, MUSA Toolkit (`>= 5.2`), `torch_musa`, and [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa):

```bash
git clone https://github.com/baiiXin/nedo-musa.git
cd nedo-musa
python -m pip install numpy scipy PyYAML trimesh smplx
python -m pip install pyvista imageio-ffmpeg  # optional, for preview video rendering
```

On first launch, the MUSA C++ extensions (`musa_fused.py`, `musa_csr.py`, `musa_hash.py`, `musa_cull.py`) compile automatically via `mcc -O3` for the active MUSA architecture and cache under `~/.cache/nedo_musa_ext/`.

### Run Examples & Training

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack `nedo-examples/` next to `nedo-musa/`:

```bash
# Single example + preview video (supports either MUSA self-trained weights or upstream checkpoints)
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
