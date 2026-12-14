# Neural Deformable Optimizer (MUSA)

[简体中文](README.md) | **English**

Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen†

\* Equal contribution † Corresponding authors

[Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [Official Repo (CUDA)](https://github.com/zhojyu/nedo) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

This repository provides a native high-performance **Moore Threads MUSA** implementation of **Neural Deformable Optimizer (NeDO)** for MTT S4000 / S5000 GPUs. It preserves full functional, configuration, and simulation-quality parity with the official [`zhojyu/nedo`](https://github.com/zhojyu/nedo) repository while tailoring compute kernels, memory layouts, and graph execution to MUSA hardware.

## MUSA Architecture Adaptations

Built on `torch_musa` and [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa), this repository introduces four native optimizations tailored to Moore Threads `mp_22` GPUs (`warpSize = 128`):

- **`muBLAS` FP16 TensorCore + Fused MUSA C++ GNN Optimizer** (`nedo/nn/musa_fused.py`): Replaces register-spilling Triton GNN kernels with `muBLAS` FP16 GEMMs and six 384-thread (`3 × 128`-lane hardware warps) `mcc -O3` C++ kernels featuring deterministic two-level FP32 neighbor-mean reduction, accelerating a 21k-vertex GNN pass from `198.6 ms` to **`1.18 ms` (`168×` speedup)**.
- **128-Lane Sub-Warp Spatial-Hash Broadphase & Narrowphase** (`nedo/collision/musa_hash.py`): Pairs a zero-CUB 3-pass × 6-bit `MUSAGraph`-capturable stable 18-bit radix sort (preserving intra-cell Morton locality) with an `8 rows × 16 lanes` barrier-free sub-warp narrowphase kernel and L2-resident 8-byte `uint2` 10-bit conservative quantized AABBs (`4.41 ms/call` full `GridQuery` on `basketball`).
- **16-Bit Conservative AABB CTA-Compacted Culling & Low-Register Elasticity** (`nedo/collision/musa_cull.py`): Accelerates contact-energy and DAT broadphase culling over multi-million Verlet pair lists via 128-bit `uint4` (`0.122 mm` conservative 16-bit AABB) loads and 256-thread shared-memory atomic compaction, paired with native low-register stretching/bending gradient kernels (`dat_pos_err = 0.0` vs Warp).
- **Hardware Conditional `MUSAGraph` Inference & High-Throughput Training** (`nedo/solver/graph.py`, `nedo/nn/musa_csr.py`, `nedo/train/`): Supports multi-step GPU-resident conditional `MUSAGraph` (`WHILE` / `IF` nodes) rollouts and accelerates self-supervised training via zero-atomic symmetric CSR neighbor-mean forward/backward kernels, single-CTA-per-segment fused node-feature and backward-normalization kernels, 64/128-way Split-K `Linear` weight-gradient GEMMs, 2-pass AABB-culled `BatchedEnergy`, and `MUSAGraph`-captured 3D-batched `Muon` + `AdamW` (`~32–47 ms/step` on official `train.yaml` `batch_size=8`, completing 500,000 steps in **`~4.5–5.5 hours`** on a single MTT S4000), while retaining full backward compatibility on CUDA GPUs.

## Installation

Tested Environment:
- **GPU**: Moore Threads MTT S4000 (48 GB), Driver & MUSA Toolkit `5.2.0`
- **Core Stack**: Python `3.10+`, `torch 2.11.0` + `torch_musa 2.11.0`, `triton 3.2.0` (MUSA)
- **Warp Backend**: [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) (`v1.12.0`)

1. Install Python dependencies in an environment with MUSA Toolkit, `torch_musa`, and `warp-musa`:

```bash
python -m pip install numpy scipy PyYAML trimesh smplx
```

2. Optional dependencies for rendering preview videos:

```bash
python -m pip install pyvista imageio-ffmpeg
```

On first launch, the MUSA C++ extensions (`musa_fused.py`, `musa_csr.py`, `musa_hash.py`, `musa_cull.py`) compile automatically via `mcc -O3` and cache their shared libraries by SHA-256 digest under `~/.cache/nedo_musa_ext/`.

## Inference

### Pretrained Checkpoints

Both official pretrained checkpoints (`checkpoints/2026-12-05.pt` and `checkpoints/2026-12-08.pt`, trained self-supervised for 500,000 steps) are included. We recommend `checkpoints/2026-12-08.pt` for standard `adaptive`-initialized scenes and `checkpoints/2026-12-05.pt` for `kick` (`JointBody`).

### Examples

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack it next to `nedo-musa/`:

```text
path/to/workspace/
├── nedo-musa/
└── nedo-examples/
```

Run the 15 official examples:

```bash
# Climbing stairs with two garments
python infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-08.pt --output outputs/two-layers
python render.py outputs/two-layers

# Playing basketball with three garments
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-08.pt --output outputs/basketball
python render.py outputs/basketball

# Breakdancing with three garments
python infer.py --config examples/configs/breakdancing.yaml --weights checkpoints/2026-12-08.pt --output outputs/breakdancing
python render.py outputs/breakdancing

# Jumping with a sleeveless dress
python infer.py --config examples/configs/jump.yaml --weights checkpoints/2026-12-08.pt --output outputs/jump
python render.py outputs/jump

# Ballet with two garments
python infer.py --config examples/configs/ballet.yaml --weights checkpoints/2026-12-08.pt --output outputs/ballet
python render.py outputs/ballet

# Five cloth sheets on a rotating sphere
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-08.pt --output outputs/sphere
python render.py outputs/sphere

# Twisting a cloth mesh
python infer.py --config examples/configs/twist.yaml --weights checkpoints/2026-12-08.pt --output outputs/twist
python render.py outputs/twist

# Folding a T-shirt with a Franka robot
python infer.py --config examples/configs/franka.yaml --weights checkpoints/2026-12-08.pt --output outputs/franka
python render.py outputs/franka

# Rumba with a dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/rumba.yaml --weights checkpoints/2026-12-08.pt --output outputs/rumba
python render.py outputs/rumba

# High kick with a multi-layer dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/kick.yaml --weights checkpoints/2026-12-05.pt --output outputs/kick
python render.py outputs/kick

# Dropping a squishy ball onto the ground (unseen volumetric elasticity)
python infer.py --config examples/configs/squishy-ball.yaml --weights checkpoints/2026-12-08.pt --output outputs/squishy-ball
python render.py outputs/squishy-ball

# Recovering a volumetric teapot from random vertex positions (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-random.yaml --weights checkpoints/2026-12-08.pt --output outputs/teapot-random
python render.py outputs/teapot-random

# Recovering a volumetric teapot from a flattened plane (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-08.pt --output outputs/teapot-flat
python render.py outputs/teapot-flat

# Hanging volumetric beam with a 100:1 mass ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-mass-ratio.yaml --weights checkpoints/2026-12-08.pt --output outputs/beam-mass-ratio
python render.py outputs/beam-mass-ratio

# Cantilever volumetric beam with a 100:1 stiffness ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-stiffness-ratio.yaml --weights checkpoints/2026-12-08.pt --output outputs/beam-stiffness-ratio
python render.py outputs/beam-stiffness-ratio
```

### Blender Export

[`render_blender.py`](render_blender.py) exports any rollout output of `infer.py` as an animated Blender scene:

```bash
blender -b -P render_blender.py -- outputs/breakdancing
```

### MTT S4000 Full 15-Case Benchmark

Full-length evaluation on a single **Moore Threads MTT S4000 (48 GB)** with unmodified official YAML scene configs and solver parameters, compared against the official [`zhojyu/nedo@8124a20`](https://github.com/zhojyu/nedo) baseline on a single NVIDIA RTX 4090:

| Case | Steps | MTT S4000 Sim (s) | MTT S4000 Steady (ms/step) | Official RTX 4090 `main@8124a20` (s) | Ratio vs Official | MTT S4000 `edge_p99` | Official `edge_p99` | Final `bad_edge` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `beam-mass-ratio` | 240 | 2.23 | 8.96 | 1.13 | 1.97× | 1.0222 | 1.0222 | 0.000000 |
| `beam-stiffness-ratio` | 240 | 2.21 | 8.88 | 0.79 | 2.80× | 1.8816 | 1.8841 | 0.000000 |
| `teapot-flat` | 480 | 2.01 | 3.75 | 5.23 | 0.38× | 1.0000 | 1.0000 | 0.000000 |
| `teapot-random` | 1,200 | 22.29 | 18.35 | 2.62 | 8.51× | 1.0000 | 1.0001 | 0.000000 |
| `squishy-ball` | 1,200 | 181.42 | 152.02 | 13.76 | 13.18× | 1.1028 | 1.1026 | 0.000000 |
| `twist` | 10,801 | 146.94 | 13.58 | 21.36 | 6.88× | 1.7788 | 1.7902 | 0.000000 |
| `sphere` | 1,800 | 92.12 | 51.59 | 10.65 | 8.65× | 1.0629 | 1.0635 | 0.000000 |
| `two-layers` | 4,040 | 115.90 | 28.69 | 11.71 | 9.90× | 1.1415 | 1.2417 | 0.000000 |
| `basketball` | 12,260 | 1,360.54 | 111.12 | 238.13 | 5.71× | 1.1266 | 1.1273 | 0.000000 |
| `breakdancing` | 11,240 | 759.03 | 67.57 | 61.32 | 12.38× | 1.3714 | 1.3317 | 0.000000 |
| `jump` | 2,890 | 46.87 | 16.17 | 16.52 | 2.84× | 1.1173 | 1.1262 | 0.000000 |
| `ballet` | 3,870 | 129.97 | 33.63 | 20.38 | 6.38× | 1.1320 | 1.1403 | 0.000000 |
| `franka` | 10,140 | 173.52 | 17.09 | 19.82 | 8.75× | 1.0280 | 1.0397 | 0.000000 |
| `rumba` | 1,452 | 41.37 | 28.31 | 5.55 | 7.45× | 1.1393 | 1.1422 | 0.000000 |
| `kick` (`2026-12-05.pt`) | 1,452 | 1,045.57 | 724.38 | 114.87 | 9.10× | 1.1013 | 1.1001 | 0.000000 |
| **14-Case Total (excl. `kick`)** | **61,853** | **3,076.40** | — | **428.99** | **7.17×** | — | — | **0.000000** |
| **All 15-Case Total** | **63,305** | **4,121.97** | — | **543.86** | **7.58×** | — | — | **0.000000** |

## Training

### Training Data

Training uses 15 garment assets from [HOOD](https://github.com/dolorousrtur/hood) and [ContourCraft](https://github.com/dolorousrtur/ContourCraft), 56 human motion sequences from [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and the [SMPL](https://smpl.is.tue.mpg.de) body model:

1. Download [hood_data.zip](https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view?usp=sharing) and [ccraft_data.zip](https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view?usp=sharing).
2. Download `SMPL_python_v.1.1.0.zip` from [SMPL](https://smpl.is.tue.mpg.de).
3. Clone `vto-dataset`:

   ```bash
   git clone https://github.com/isantesteban/vto-dataset.git
   ```

Unpack the archives under a `datasets/` directory next to `nedo-musa/`:

```text
path/to/workspace/
├── nedo-musa/
└── datasets/
    ├── SMPL_python_v.1.1.0/
    ├── hood_data/
    ├── ccraft_data/
    └── vto-dataset/
```

Prepare the cached garment meshes and motion sequences:

```bash
python prepare_data.py --config train.yaml
```

### Start Training

Training runs with static-bucketed `MUSAGraph` forward/backward capture, zero-atomic CSR graph aggregation, Split-K `Linear` weight gradients, and `MUSAGraph`-captured 3D-batched `Muon` + `AdamW` (on a single MTT S4000 with official `train.yaml` `batch_size=8` and `~41.5k` mean vertices/step: **`~47 ms/step`** during early `horizon=1` ramp and **`~32 ms/step`** in long-horizon steady state, completing all 500,000 steps in **`~4.5–5.5 hours`**):

```bash
python train.py --config train.yaml --output outputs/train

# Resume
python train.py --config train.yaml --output outputs/train --resume outputs/train/checkpoint.pt
```

## Repository Structure

```text
nedo-musa/
├── checkpoints/        # Pretrained weights
├── examples/           # 15 official scene configs and builders
├── nedo/               # Core library
│   ├── collision/      # MUSA sub-warp spatial hash (musa_hash.py), 16-bit culling (musa_cull.py), body BVH, DAT
│   ├── energy/         # Elasticity, contact, and stitches
│   ├── nn/             # Neural network, FP16 inference fusion (musa_fused.py), and training CSR/feature kernels (musa_csr.py)
│   ├── solver/         # Solver and hardware conditional MUSAGraph / CUDAGraph
│   └── train/          # Self-supervised training loop, dataset, and SMPL helpers
├── config.yaml         # Default configuration
├── train.yaml          # Training configuration
├── prepare_data.py     # Training data preparation entrypoint
├── train.py            # Training entrypoint
├── infer.py            # Inference entrypoint
├── render.py           # Rollout preview renderer
└── render_blender.py   # Rollout export to Blender
```

## Citation

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

## Acknowledgements

This repository builds upon the official [NeDO (`zhojyu/nedo`)](https://github.com/zhojyu/nedo) release. The Divide and Truncate (DAT) implementation in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton), and MUSA Warp execution is powered by [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) (alongside the [`mujoco_warp_musa`](https://github.com/MooreThreads/mujoco_warp_musa) ecosystem). Training data and benchmark assets incorporate [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), [VTO-Dataset](https://github.com/isantesteban/vto-dataset), [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), and [Newton](https://github.com/newton-physics/newton). Thanks to the authors of the projects above.

## License

NeDO is licensed under [Apache License 2.0](LICENSE).
