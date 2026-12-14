# Neural Deformable Optimizer (MUSA)

**简体中文** | [English](README_EN.md)

Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen†

\* 共同一作 † 通讯作者

[项目主页](https://zhoujingyu.com/nedo/) | [论文](https://zhoujingyu.com/nedo.pdf) | [官方仓库 (CUDA)](https://github.com/zhojyu/nedo) | [视频 (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [视频 (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

本仓库提供 **Neural Deformable Optimizer (NeDO)** 面向摩尔线程（Moore Threads）**MUSA** 架构显卡（如 MTT S4000 / S5000）的原生高性能移植与优化实现，在与官方仓库 [`zhojyu/nedo`](https://github.com/zhojyu/nedo) 保持完全一致的场景配置、求解器参数与仿真质量的前提下，充分发挥 MUSA 原生算子、TensorCore 与条件图执行性能。

## MUSA 架构适配与核心优化

针对摩尔线程 MTT S4000（`mp_22` 架构，硬件线程束宽度 `warpSize = 128`）的硬件特征，本仓库在 `torch_musa` + [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) 基础上实现了以下原生优化：

- **`muBLAS` FP16 TensorCore + 原生 C++ 融合图网络优化器**（`nedo/nn/musa_fused.py`）：以 `muBLAS` FP16 矩阵乘配合 6 个 384 线程（`3 × 128`-lane 硬件束）`mcc -O3` C++ 融合核与确定性两级 FP32 邻域均值归约替代高寄存器溢出的 Triton 图网络核，单次 GNN 迭代在 2.1 万顶点规模下从 `198.6 ms` 降至 **`1.18 ms`（提速 `168×`）**。
- **128-lane 子线程束空间哈希碰撞检测**（`nedo/collision/musa_hash.py`）：宽相采用零 CUB 依赖的三趟 6-bit 稳定 18-bit 基数排序（100% 保持网格内 Morton 空间局部性且支持 `MUSAGraph` 全图捕获），窄相采用单硬件束 `8 行 × 16 连续通道` 无屏障并行与驻留 L2 的 8 字节 `uint2` 10-bit 保守量化包围盒预筛，`basketball` 单次完整空间哈希查询耗时仅 **`4.41 ms`**。
- **16-bit 保守量化包围盒共享内存归约剔除与低寄存器弹性梯度**（`nedo/collision/musa_cull.py`）：以 128-bit `uint4` 向量化加载的 `0.122 mm` 保守量化包围盒配合 256 线程块共享内存原子归约压缩活跃接触对，并以低寄存器原生 C++ 核计算布料拉伸与铰链弯曲梯度，与 Warp 原版数值逐位一致（`dat_pos_err = 0.0`）。
- **硬件条件图驻留求解与全图捕获高速训练**（`nedo/solver/graph.py`、`nedo/nn/musa_csr.py`、`nedo/train/`）：完整适配 MUSA 硬件条件图（`WHILE` / `IF` 节点）多步驻留推理；针对训练路径实现零原子对称 CSR 邻域均值前反向核、单线程块分段特征/梯度归一化融合核、64/128 路 Split-K 线性层权重梯度、两趟量化包围盒裁剪 `BatchedEnergy` 以及 `MUSAGraph` 全图捕获 3D 批处理 `Muon` + `AdamW` 优化器，官方 `train.yaml`（`batch_size=8`）单卡稳态达 **`~32–47 ms/step`**（500,000 步完整训练仅需 **`~4.5–5.5 小时`**），同时在 CUDA 设备上保持完整向后兼容。

## 环境安装

实测硬件与软件环境：
- **GPU**：Moore Threads MTT S4000 (48 GB)，Driver / MUSA Toolkit `5.2.0`
- **基础框架**：Python `3.10+`、`torch 2.11.0` + `torch_musa 2.11.0`、`triton 3.2.0` (MUSA)
- **Warp 后端**：[`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa) (`v1.12.0`)

1. 在已安装 MUSA Toolkit、`torch_musa` 与 `warp-musa` 的环境中安装其余 Python 依赖：

```bash
python -m pip install numpy scipy PyYAML trimesh smplx
```

2. （可选）安装快速预览视频渲染依赖：

```bash
python -m pip install pyvista imageio-ffmpeg
```

首次运行推理或训练时，`nedo/nn/musa_fused.py`、`nedo/nn/musa_csr.py`、`nedo/collision/musa_hash.py` 与 `nedo/collision/musa_cull.py` 会通过 `mcc -O3` 自动即时编译并按 SHA-256 缓存至 `~/.cache/nedo_musa_ext/`。

## 推理运行

### 预训练权重

仓库内置官方预训练权重 `checkpoints/2026-12-05.pt` 与 `checkpoints/2026-12-08.pt`（自监督训练 500,000 步）。推荐常规场景使用 `checkpoints/2026-12-08.pt`（适配默认 `adaptive` 初始化），`kick`（`JointBody` 耦合运动）使用 `checkpoints/2026-12-05.pt`。

### 官方算例

下载 [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) 并解压至仓库同级目录：

```text
path/to/workspace/
├── nedo-musa/
└── nedo-examples/
```

运行全部 15 个官方算例：

```bash
# 双层服装爬楼梯
python infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-08.pt --output outputs/two-layers
python render.py outputs/two-layers

# 三层服装打篮球
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-08.pt --output outputs/basketball
python render.py outputs/basketball

# 三层服装街舞
python infer.py --config examples/configs/breakdancing.yaml --weights checkpoints/2026-12-08.pt --output outputs/breakdancing
python render.py outputs/breakdancing

# 无袖连衣裙跳跃
python infer.py --config examples/configs/jump.yaml --weights checkpoints/2026-12-08.pt --output outputs/jump
python render.py outputs/jump

# 双层服装芭蕾
python infer.py --config examples/configs/ballet.yaml --weights checkpoints/2026-12-08.pt --output outputs/ballet
python render.py outputs/ballet

# 五层布料落于旋转球面
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-08.pt --output outputs/sphere
python render.py outputs/sphere

# 布料旋转扭绞
python infer.py --config examples/configs/twist.yaml --weights checkpoints/2026-12-08.pt --output outputs/twist
python render.py outputs/twist

# Franka 机械臂叠 T 恤
python infer.py --config examples/configs/franka.yaml --weights checkpoints/2026-12-08.pt --output outputs/franka
python render.py outputs/franka

# 多裁片缝合礼服伦巴舞（未见缝合能量泛化）
python infer.py --config examples/configs/rumba.yaml --weights checkpoints/2026-12-08.pt --output outputs/rumba
python render.py outputs/rumba

# 多层多裁片缝合礼服高抬腿（未见缝合能量泛化）
python infer.py --config examples/configs/kick.yaml --weights checkpoints/2026-12-05.pt --output outputs/kick
python render.py outputs/kick

# 软球跌落回弹（未见四面体体积弹性泛化）
python infer.py --config examples/configs/squishy-ball.yaml --weights checkpoints/2026-12-08.pt --output outputs/squishy-ball
python render.py outputs/squishy-ball

# 随机顶点恢复四面体茶壶（未见体积弹性泛化）
python infer.py --config examples/configs/teapot-random.yaml --weights checkpoints/2026-12-08.pt --output outputs/teapot-random
python render.py outputs/teapot-random

# 压平平面恢复四面体茶壶（未见体积弹性泛化）
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-08.pt --output outputs/teapot-flat
python render.py outputs/teapot-flat

# 100:1 质量比悬垂四面体梁（未见体积弹性泛化）
python infer.py --config examples/configs/beam-mass-ratio.yaml --weights checkpoints/2026-12-08.pt --output outputs/beam-mass-ratio
python render.py outputs/beam-mass-ratio

# 100:1 刚度比悬臂四面体梁（未见体积弹性泛化）
python infer.py --config examples/configs/beam-stiffness-ratio.yaml --weights checkpoints/2026-12-08.pt --output outputs/beam-stiffness-ratio
python render.py outputs/beam-stiffness-ratio
```

### Blender 场景导出

除 `render.py` 快速预览外，可使用 [`render_blender.py`](render_blender.py) 将仿真结果导出为带动画缓存的 Blender 场景：

```bash
blender -b -P render_blender.py -- outputs/breakdancing
```

### MTT S4000 全量 15 算例实测基准

以下为单卡 **Moore Threads MTT S4000 (48 GB)** 在 100% 原版 YAML 场景配置与求解器参数下的全长实测数据（对比单卡 NVIDIA RTX 4090 上最新官方 [`zhojyu/nedo@8124a20`](https://github.com/zhojyu/nedo) 实测基准）：

| 算例 | 步数 | MTT S4000 耗时 (s) | MTT S4000 稳态 (ms/step) | 官方 RTX 4090 `main@8124a20` (s) | 相对官方耗时比 | MTT S4000 终帧 `edge_p99` | 官方终帧 `edge_p99` | 终帧坏边率 |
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
| **14 算例合计（除 `kick`）** | **61,853** | **3,076.40** | — | **428.99** | **7.17×** | — | — | **0.000000** |
| **全部 15 算例合计** | **63,305** | **4,121.97** | — | **543.86** | **7.58×** | — | — | **0.000000** |

## 自监督训练

### 数据准备

训练使用来自 [HOOD](https://github.com/dolorousrtur/hood) 与 [ContourCraft](https://github.com/dolorousrtur/ContourCraft) 的 15 件服装网格、[VTO-Dataset](https://github.com/isantesteban/vto-dataset) 的 56 段人体运动序列以及 [SMPL](https://smpl.is.tue.mpg.de) 人体模型：

1. 下载 [hood_data.zip](https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view?usp=sharing) 与 [ccraft_data.zip](https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view?usp=sharing)。
2. 从 [SMPL](https://smpl.is.tue.mpg.de) 下载 `SMPL_python_v.1.1.0.zip`。
3. 克隆 `vto-dataset`：

   ```bash
   git clone https://github.com/isantesteban/vto-dataset.git
   ```

解压并放置于仓库同级 `datasets/` 目录：

```text
path/to/workspace/
├── nedo-musa/
└── datasets/
    ├── SMPL_python_v.1.1.0/
    ├── hood_data/
    ├── ccraft_data/
    └── vto-dataset/
```

预处理并生成训练缓存：

```bash
python prepare_data.py --config train.yaml
```

### 启动训练

训练流程自动启用 `TrainingBatch` 前向/反向 `MUSAGraph` 静态分桶图捕获、零原子 CSR 图聚合、Split-K 线性层反向与 `MUSAGraph` 版 3D 批处理 `Muon` + `AdamW` 优化器（单卡 MTT S4000 在官方 `train.yaml` `batch_size=8`、15 件服装平均 `~4.15 万` 顶点/步配置下，前期高频重置阶段约 **`47 ms/step`**，长序列稳态阶段约 **`32 ms/step`**，完整 500,000 步训练约 **`4.5–5.5 小时`**）：

```bash
python train.py --config train.yaml --output outputs/train

# 断点续训
python train.py --config train.yaml --output outputs/train --resume outputs/train/checkpoint.pt
```

## 仓库目录结构

```text
nedo-musa/
├── checkpoints/        # 官方预训练权重
├── examples/           # 15 个官方算例配置与程序化场景构造
├── nedo/               # 核心求解器与网络实现
│   ├── collision/      # MUSA 子束空间哈希 (musa_hash.py)、量化包围盒剔除 (musa_cull.py)、人体 BVH 与 DAT
│   ├── energy/         # 布料/四面体弹性势能、接触摩擦与缝合约束
│   ├── nn/             # 图网络、推理融合核 (musa_fused.py) 与训练零原子 CSR/特征融合核 (musa_csr.py)
│   ├── solver/         # 求解器与硬件条件图 (MUSAGraph / CUDAGraph)
│   └── train/          # 自监督训练循环、图捕获批处理、数据集与 SMPL 工具
├── config.yaml         # 默认物理与求解器配置
├── train.yaml          # 训练超参数配置
├── prepare_data.py     # 训练数据预处理入口
├── train.py            # 自监督训练入口
├── infer.py            # 场景推理入口
├── render.py           # 快速预览视频渲染脚本
└── render_blender.py   # Blender 动画场景导出脚本
```

## 引用

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

## 致谢

本仓库基于官方 [NeDO (`zhojyu/nedo`)](https://github.com/zhojyu/nedo) 构建，`nedo/collision/` 中的 Divide and Truncate (DAT) 实现改编自 [Newton](https://github.com/newton-physics/newton)，MUSA 设备端 Warp 能力由摩尔线程 [`MooreThreads/warp-musa`](https://github.com/MooreThreads/warp-musa)（及 [`mujoco_warp_musa`](https://github.com/MooreThreads/mujoco_warp_musa) 生态）提供支持。预训练数据与评测场景资产分别来自 [HOOD](https://github.com/dolorousrtur/hood)、[ContourCraft](https://github.com/dolorousrtur/ContourCraft)、[VTO-Dataset](https://github.com/isantesteban/vto-dataset)、[Gaia](https://github.com/AnkaChan/Gaia)、[D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023)、[Codim-IPC](https://github.com/ipc-sim/Codim-IPC) 与 [Newton](https://github.com/newton-physics/newton)。谨向上述项目作者致谢。

## 开源许可

本项目采用 [Apache License 2.0](LICENSE) 许可证开源。
