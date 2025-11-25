# OKVIS baseline (no NN) run command (WSL + LAP3GPU)
最基本功能：不启用任何 IMU / VIS 神经网络
conda activate LAP3GPU   # 如已激活可省略
cd /mnt/f/LOCATE/okvis-master/build_wsl_q_vis_imu

./okvis_app_synchronous \
  ../config/config_fpga_p2_euroc.yaml \
  /mnt/f/SLAMdata/euroc/V1_03_difficult/mav0




在 WSL (bash) + conda 环境 `LAP3GPU` 下，只跑 IMU（启用 IMU NN、复用 `imu_uncertainty/tmp` 已有结果）的推荐命令：

```bash
# 进入 build_wsl_q_vis_imu 目录
cd /mnt/f/LOCATE/okvis-master/build_wsl_q_vis_imu

# 可选：设置 Python 和设备
export OKVIS_PYTHON_CMD=python
export OKVIS_NN_DEVICE=cuda

# 运行 IMU-only 配置（EuRoC V2_02_medium）
./okvis_app_synchronous \
    ../config/config_fpga_p2_euroc_imu_only.yaml \
    /mnt/f/SLAMdata/euroc/V2_02_medium/mav0
```

说明：
- `OKVIS_PYTHON_CMD` 不设时默认 `python`；这里建议在已激活的 `LAP3GPU` 环境中使用系统默认 python。
- `OKVIS_NN_DEVICE` 可以改成 `cpu`。
- IMU NN 会优先复用 `imu_uncertainty/tmp` 下已存在、首行样本数 `K` 匹配的 `*.txt`，否则自动重新生成。

## IMU + 视觉 q 模式（IMU NN + VIS q，仅 q，不用 VIS sigma）

在 WSL (bash) + conda 环境 `LAP3GPU` 下，同时启用 IMU NN 和视觉 q（`config_fpga_p2_euroc_imu_q.yaml`，其中 `enableImuNN=1, enableVisNN=1, useSigmaFromNN=0, useQ=1`）的推荐命令：

```bash
# 终端 1：启动 IMU NN daemon（复用 imu_uncertainty/tmp）
conda activate LAP3GPU
cd /mnt/f/LOCATE/okvis-master/imu_uncertainty

python serve_imu_daemon.py \
  --tmp_dir /mnt/f/LOCATE/okvis-master/imu_uncertainty/tmp \
  --fold_root /mnt/f/LOCATE/okvis-master/imu_uncertainty/imu_mh \
  --device cuda \
  --sleep_ms 10 \
  --verbose

# 终端 2：启动视觉 q 服务器（VIS NN 只提供 q，不改 sigma）
conda activate LAP3GPU
cd /mnt/f/LOCATE/okvis-master/vis_uncertainty

python predict_server.py \
  --fold_root /mnt/f/LOCATE/okvis-master/vis_uncertainty/V2_02_medium \
  --calibrator_json /mnt/f/LOCATE/okvis-master/vis_uncertainty/V2_02_medium/calibrator_oof.json \
  --geom_stats /mnt/f/LOCATE/okvis-master/vis_uncertainty/V2_02_medium/geom_stats_24d.npz \
  --tmp_dir /mnt/f/LOCATE/okvis-master/vis_uncertainty/tmp \
  --device cuda

# 终端 3：运行 OKVIS（IMU NN + 视觉 q）
conda activate LAP3GPU
cd /mnt/f/LOCATE/okvis-master/build_wsl_q_vis_imu

export OKVIS_PYTHON_CMD=python
export OKVIS_NN_DEVICE=cuda
export OKVIS_NN_DAEMON=1
export OKVIS_NN_WAIT_MS=5000

./okvis_app_synchronous \
    ../config/config_fpga_p2_euroc_imu_q.yaml \
    /mnt/f/SLAMdata/euroc/V2_02_medium/mav0
```

说明：
- `config_fpga_p2_euroc_imu_q.yaml` 中 IMU NN 开启（`enableImuNN=1`），VIS NN 仅用于输出 q（`enableVisNN=1, useSigmaFromNN=0, useQ=1`），视觉观测方差仍为常数。
- 视觉服务器会监听 `vis_uncertainty/tmp` 下的 `*.bin`，生成对应 `*.txt`，供 OKVIS 读取 q.

## VIS-only 模式（仅视觉 q，IMU NN 关闭）

在 WSL (bash) + conda 环境 `LAP3GPU` 下，只启用视觉 NN（IMU NN 关闭，VIS NN 只提供 q，不改视觉 sigma）的推荐命令：

```bash
# 终端 1：启动视觉 q 服务器（VIS NN 只提供 q，不改 sigma）
conda activate LAP3GPU
cd /mnt/f/LOCATE/okvis-master/vis_uncertainty

python predict_server.py \
  --fold_root /mnt/f/LOCATE/okvis-master/vis_uncertainty/V2_02_medium \
  --calibrator_json /mnt/f/LOCATE/okvis-master/vis_uncertainty/V2_02_medium/calibrator_oof.json \
  --geom_stats /mnt/f/LOCATE/okvis-master/vis_uncertainty/V2_02_medium/geom_stats_24d.npz \
  --tmp_dir /mnt/f/LOCATE/okvis-master/vis_uncertainty/tmp \
  --device cuda

# 终端 2：运行 OKVIS（VIS-only，使用 config_fpga_p2_euroc_q_only.yaml）
conda activate LAP3GPU
cd /mnt/f/LOCATE/okvis-master/build_wsl_q_vis_imu

export OKVIS_PYTHON_CMD=python
export OKVIS_NN_DEVICE=cuda
export OKVIS_NN_DAEMON=1
export OKVIS_NN_WAIT_MS=5000

./okvis_app_synchronous \
    ../config/config_fpga_p2_euroc_q_only.yaml \
    /mnt/f/SLAMdata/euroc/V2_02_medium/mav0
```

说明：

- `config_fpga_p2_euroc_q_only.yaml` 中 VIS NN 开启（`enableVisNN=true, useSigmaFromNN=false, useQ=true`），IMU NN 关闭（`enableImuNN=false`）。
- 如果不设置 `OKVIS_NN_DAEMON`，则会退回到逐帧调用 `predict_once.py` 的模式（较慢），一般推荐按上面的 daemon 模式使用 VIS NN.

## VIS-only + V1_03_difficult（仅视觉 q，IMU NN 关闭，V1_03 模型）

在 WSL (bash) + conda 环境 `LAP3GPU` 下，使用 V1_03_difficult 数据集和 `V1_03_difficult` 视觉模型、只启用视觉 q（`config_fpga_p2_euroc_q_only.yaml`，其中 `enableVisNN=1, enableImuNN=0, useSigmaFromNN=0, useQ=1`）的推荐命令：

```bash
# 终端 1：启动视觉 q 服务器（VIS NN 只提供 q，不改 sigma）
conda activate LAP3GPU
cd /mnt/f/LOCATE/okvis-master/vis_uncertainty

python predict_server.py \
  --fold_root /mnt/f/LOCATE/okvis-master/vis_uncertainty/V1_03_difficult \
  --calibrator_json /mnt/f/LOCATE/okvis-master/vis_uncertainty/V1_03_difficult/calibrator_oof.json \
  --geom_stats /mnt/f/LOCATE/okvis-master/vis_uncertainty/V1_03_difficult/geom_stats_24d.npz \
  --tmp_dir /mnt/f/LOCATE/okvis-master/vis_uncertainty/tmp \
  --device cuda

# 终端 2：运行 OKVIS（VIS-only + V1_03_difficult）
conda activate LAP3GPU
cd /mnt/f/LOCATE/okvis-master/build_wsl_q_vis_imu

export OKVIS_PYTHON_CMD=python
export OKVIS_NN_DEVICE=cuda
export OKVIS_NN_DAEMON=1
export OKVIS_NN_WAIT_MS=5000

./okvis_app_synchronous \
    ../config/config_fpga_p2_euroc_q_only.yaml \
    /mnt/f/SLAMdata/euroc/V1_03_difficult/mav0
```

说明：
- 当前使用的是 `V1_03_difficult/geom_stats_24d.npz` 作为几何特征归一化文件，如后续重新统计 geom_stats，可将 `--geom_stats` 指向新的路径。
- OKVIS 端启用 VIS NN + `useQ=1`、`useSigmaFromNN=0`，因此只使用视觉 q 进行观测筛选和加权，视觉方差仍为常数；IMU NN 保持关闭.
