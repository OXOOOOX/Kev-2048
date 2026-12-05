# 实验计划与日志：V3 无 Afterstate 纯盲棋 RL（方向 1 高占比后期分叉保链 + 方向 2 非对称老师防臭棋护栏）

依据 [训练实验日志模板](training-logging.template.md) 与 [训练进度协议](../../workbench/TRAINING-WATCH.md) 建立，锁定 **纯盲棋原生 Prompt 单次前向（零 Afterstate、零树搜索、约 52 ms/步）**、**CUDA FP32 确定性模式** 与 **`final_test_seeds_used = 0`**。

## 1. 起点身份与核心改进

- **起点与 KL 锚点**：[`P1_iter-001`](../../runs/p1-rl-grpo-v2-20261202/checkpoints/iter-001)（150 粒跨池均分 **`4367.23`**，`<128=1.3%`，`256+=86.0%`，`512+=38.0%`，`1024+=2/150`，D3 Cost **`0.1118`**，`late Sev=12.9%`）
  - `head.pt` SHA-256：`ff6761659a046cb8f388a42dd64183a922b5f9d9464cecdfb164d19a016f9125`
  - `adapter_model.safetensors` SHA-256：`c29282e5e22a333be087fd384add7dc8810f9f836136376bb4fdb90be63fbe3f`
  - Frozen Qwen Base（`assets/qwen-base`）SHA-256：`dc3533967e638fd31be54f884778d661ef19d9ce1f6edef305b07d539034cdfc`
- **方向 1 + 方向 2 合并设计（直击 150 局死因诊断）**：
  1. **高占比后期 State-Forked 反事实为主力**：每轮从当轮轨迹与跨轮高块蓄水池中抽取 `128` 张唯一中后期关键盘面（`60% >=256`、`30% ==128`、`10%` 紧促 `64`），每合法动作跑 `R=2` 条共享随机数（CRN）`H=32` 步续跑并用交叉拟合 `ValueCriticHead` 自举；将全动作反事实分叉在 PPO 批次中的占比从 P1 的 `2.0%` 提升至 **`40.0%`**（`1024 / 2560`）。
  2. **蛇形保链结构步级奖励**：针对 90% 占角死亡、19% 次大块脱链、18% 主动 `up` 破角，在 `canonBL` 帧升级步级奖励：保留 `0.70*log1p(gain) + 0.04*empty_frac + 0.025*corner_kept`，新增 **次大块邻接底左角（`+0.020`）**、**底行单调链（`+0.015`）** 及 **非被迫主动 `up` 破角惩罚（`-0.08`）**；终局回报加大 `512 / 1024 / 2048` 里程碑梯度。
  3. **非对称老师防臭棋护栏（Asymmetric Blunder Guardrail）**：吸取 P2 全盘模仿退步教训，**不逼模型学老师首选**，仅对局部老师（`<256` 用 `depth=3`，`>=256` 用 `depth=4`）判为明确重错的动作（`cost > 0.30`）定义单边臭棋度 `blunder(s,a) = max(0, cost - 0.30) / 0.70`：
     - 安全动作（`cost <= 0.30`）`blunder = 0`，动作偏好 100% 由真实盲棋自博弈回报决定；
     - 仅对 `cost > 0.30` 的致命臭棋施加优势扣减与显式概率质量护栏损失 `beta_blunder * sum_a p_new(a) * blunder(s,a)`。
  4. **稳健优化**：保留 P1 的温度梯度单位化修正、2 折交叉拟合 `ValueCriticHead`（导出零泄露）、跨轮持久化 `AdamW`、温和低学习率（`head_lr=2.5e-6`, `adapter_lr=7.5e-7`）与 `P1_iter-001` 锚定 KL（`beta_kl=0.05`）。

## 2. 目录和日志

```text
runs/p15-rl-v3-fork-guardrail-20261204/
  progress.jsonl            # 控制台实时发现（单写入方，kev2048.training.v1）、批次盘面和候选概率
  resolved-config.json      # 实际生效配置、FP32/Dropout 约束、超参与检查点 SHA-256
  environment.json
  data/manifest.json        # V3_TRAIN / RL_VAL / 150 粒复核种子隔离证明与 final_test_seeds_used=0
  train.jsonl               # 逐 PPO step：loss、pg_loss、fork_pg_loss、blunder_loss、kl、entropy、显存
  epochs.jsonl              # 逐轮统计：全轨迹、分叉、Critic OOF R²、臭棋率与 RL_VAL(30) 指标
  games_val/
  games_rep150/             # 150 粒跨池盲测复核（对比 DAgger_BL_R2 / RL_GRPO_iter4 / P1_iter-001）
  checkpoints/manifest.json
  decisions.jsonl
  audit.json
  artifacts.sha256.json
  REPORT.md
```

## 3. 种子隔离

- `V3_TRAIN_SEEDS`：`RL_TRAIN_SEEDS[1000:2000]`（`3111281000–3111281999`，全新未曝光）
- `RL_VAL_SEEDS`（30 粒过程选模）：`3111290000–3111290029`
- 独立 150 粒跨池盲测复核：`FRESH_DEV50_SEEDS + BLIND_DEV50_SEEDS + RL_BLIND_DEV50_SEEDS`
- 封存 `final_test`（`2611230200–2611230699`）：**`final_test_seeds_used = 0`**

## 4. 正式运行前的短试

- [x] 用本次实际入口和独立短试目录验证事件发布，检查覆盖本次实际执行的阶段及终态。
- [x] 打开实际控制台及 `/channels`，记录任务出现、进度更新和终态。训练任务另点开实际批次，核对轮次、更新步数、盘面、动作标签和训练前向候选概率。
- [x] 用小样本检查失败或主动中止的状态呈现，将命令、检查结果和短试路径保存到实验记录。
- [x] 锁定数据和生效配置，确认开发种子与训练种子隔离、最终 500 个测试种子用量为 0、精度符合约定。

## 5. 短试与控制台验证记录

- **L0 单测**：`.venv\Scripts\python.exe -B -m unittest tests.test_rl_v3_fork_guardrail -v` → `4/4 OK`（非对称 `cost<=0.30` 零干扰与臭棋梯度、蛇形保链奖励与非被迫主动 `up` 惩罚、`step=0` 精确性与高块分叉筛选）。
- **L1 正常 2 轮短试**：`.venv\Scripts\python.exe -B -u -m kev2048_release.head_capacity.rl_v3_fork_guardrail --out runs/p15-rl-v3-short-trial-20261204 --short-trial --iters 2`
  - 目录：[runs/p15-rl-v3-short-trial-20261204](../../runs/p15-rl-v3-short-trial-20261204)
  - 审计与等价：`audit.json` `passed=true`（`strict_json=10`, `strict_jsonl=11`, `gameplay_traces=6`, `final_test_seeds_used=0`, 零 Critic/Aux 权重泄露）；`step0_check` (`ratio_mean=1.0000187`, `mean_kl=-7.82e-09`, `dropout_modules_zero=186`)；第 2 轮 `adam_restored=true`、`blunder_mass` 从 `0.3585` 降至 `0.3171`、`critic_oof_r2` 升至 `0.134`；两轮独立重载均 `max_logit_diff=0.0`, `argmax_flips=0`。
- **L1 异常终态短试**：`.venv\Scripts\python.exe -B -u -m kev2048_release.head_capacity.rl_v3_fork_guardrail --out runs/p15-rl-v3-short-err-20261204 --simulate-error`
  - 目录：[runs/p15-rl-v3-short-err-20261204](../../runs/p15-rl-v3-short-err-20261204)（`exit=1`）
- **Workbench 控制台实测验收（`http://127.0.0.1:8768`）**：
  - `/channels` 自动发现 `p15-rl-v3-short-trial-20261204`（`watch-training-934a1a88cf03a82d`, `status="completed", phase="completed"`）与 `p15-rl-v3-short-err-20261204`（`watch-training-72039ea8bbb63062`, `status="error", phase="error"`）。
  - 浏览器核对完整 2 轮阶段流（`starting -> evaluate -> data_collection(rollout + fork) -> teacher_labeling(blunder-guardrail) -> train_cache -> optimizer -> evaluate -> completed`），点开第 1 轮第 1 步第 1 盘（`[[0,0,0,0],[0,0,0,0],[0,0,0,0],[4,2,2,0]]`）确认更新前候选概率（`up=60.63%, down=null, left=35.42%, right=3.94%`）与动作标签显示完整；错误短试页面正确呈现 `失败 / 执行出错`。

## 6. 正式运行完成记录

- **归档报告**：[p15-rl-v3-fork-guardrail-20261204.md](../reports/p15-rl-v3-fork-guardrail-20261204.md)（运行目录：`runs/p15-rl-v3-fork-guardrail-20261204`）。
- **审计与隔离**：`audit.json` `passed=true`（`strict_json_files_checked=17`, `strict_jsonl_files_checked=306`, `gameplay_traces_verified=300`, `final_test_seeds_used=0`）。
- **验证与 150 粒盲测复核结果**：
  - 最优检查点 `V3_iter-004`：`RL_VAL` 均分 **`5589.73`**（中位 `5594.0`、`256+` `29/30`、`512+` `16/30`、`1024+` `2/30`）。
  - 150 粒跨开发盲测池：Mean **`4821.52`**、Median **`4348.0`**、`<128 = 2/150 (1.3%)`、`256+ = 131/150 (87.3%)`、`512+ = 67/150 (44.7%)`、`1024+ = 6/150`、D3 Cost **`0.1075 / late 0.0936`**。
  - 配对对照：vs `P1_iter-001` **`86W–63L–1T`**（`+454.29`, `p=0.0714`）；vs `RL_GRPO_iter4` **`86W–64L–0T`**（`+546.91`, `p=0.0402`）。
