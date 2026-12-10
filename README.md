# Kev 2048 实验与回放

用 Kev 学玩 2048。本仓库是**可克隆的实验快照**，不是训练服务器。正式训练和完整数据保留在云端；其他设备可以复用训练代码、查看已完成实验和离线回放。

## 本地监控和即时回看

- **即时回看**：双击 `workbench/index.html`，点「即时回看」，可先选项目的 `runs/` 或 `experiments/traces/` 文件夹再勾选记录，也可直接选择 `moves.jsonl`。不联网，不加载模型。比较时仅对齐步数，两边的棋盘不一定相同。已有实测棋局保留在 `experiments/traces/`，可直接导入；仓库不再单独保存一份录好的 HTML 棋局。
- **只读监控**：从仓库根目录运行 `python workbench/live.py`，打开 `http://127.0.0.1:8765/`。默认不启动模型、不开放控制命令，可显式联接本机训练、推理、测速文件。详细步骤见 [工作台说明](workbench/README.md)。

## 重跑训练和评测

见 [TRAINING.md](TRAINING.md)。先跑规则与数据校验，再按文档准备固定版本的 Kev 模型，运行小规模训练和评测。正式配方及训练/验证盘面在 `data/stock_scale/`。**下载权重是单独的步骤**；此仓库不内置上游模型、训练环境或云端检查点。新的运行结果请放在本地 `runs/`，不要直接覆盖历史档案。

Windows 笔记本可以按 [PowerShell 测速步骤](TRAINING.md#benchmark-the-windows-laptop-powershell)对照同一训练配置的 CPU 和 CUDA 用时；启动、编码、训练和重载分开记录。Apple Silicon（macOS M 系列芯片）可以按 [Apple Silicon 使用与测速步骤](TRAINING.md#apple-silicon-macos-m-series)使用 `--device mps`、可选 `--backend mlx` 快速推理，并运行 `./start-workbench.sh` 启动工作台。

## Google Colab 云端训练

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OXOOOOX/Kev-2048/blob/main/colab/kev2048_colab_train.ipynb)

- 运行 [Colab 训练 Notebook](colab/kev2048_colab_train.ipynb) 可在 Linux CUDA GPU（T4 16GB / L4 24GB / A100 40–80GB）上以严格 **FP32** 从最新冠军 `V31_iter-003` 继续在线 RL 训练与 150 粒盲测，并自动按显存适配 `microbatch` 与梯度检查点。
- 先在本机仓库根目录执行 `python tools/make_colab_bundle.py`，生成不包含在 Git 内的 `.local/kev2048-colab-bundle-v31-20261210.tar.gz` 与 `.sha256`（内含 `plan.json`、冠军检查点与 150 粒对照轨迹），上传至 Google Drive `MyDrive/Kev-2048/bundles/` 即可一键挂载解包；Google Drive 同步保存 `runs/` 断线续跑备份，最终 500 粒 `final_test` 种子保持永久封存（`final_test_seeds_used = 0`）。

## 实验档案

`experiments/` 只收已经完成的记录。失败结果也保留。区分固定盘面上与搜索老师的一致率，以及从新开局实际打到多大的方块。它们衡量的是不同的事。搜索用于生成或标注训练数据；纯 Kev 评测时，不用搜索代打。

## 同步与备份

- Git 跟踪代码、配置、依赖版本、样例数据，以及核验完的实验和回放。
- 完整训练数据、模型权重、运行缓存、密钥和临时日志不进 Git。重要权重和全量日志需要独立的私有备份。
- 更新档案时新增记录或版本，不覆盖旧结果；不要把尚未结束的测试记作已完成。
