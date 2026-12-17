# 模型架构与工程设计说明（v5.2 Final）

代码入口：`experiments/data_v5/v52_final.py`，核心组件位于 `v5_core.py`、`panel_store.py`、`period_context.py`、`evidence_graph.py`。

---

## 1. 整体架构：`Hybrid_v52_Final` 双轨体系

针对实证发现的“宏观环境变量日期记忆过拟合”与“Close-to-Close 目标次日涨停拒单/跳空回吐”两大结构性问题，最终版采用**输入去环境化 + 排序与概率双轨协同**：

1. **Track A（可执行 `Next-Open T+1` 选股排序轨道）**：
   将 `M6_evolved_v52_r2` 的 `head_oo_rank` 与 `B2_hgb_exec_v52` 的树回归预测分别在单日横截面内做标准正态排名归一化（`cross_sectional_rank_z`），以无偏 **50 / 50** 合成最终下单评分 `hybrid_oo_score`：
   - 两个基模型训练目标均为 **`open[t+1] -> open[t+1+h]` 截面百分比排名**，且训练时直接掩码 `t` 日涨停/一字板不可买入标的。
   - 实盘回测在 `test_2025` / `test_2026` 保持 `99.5%+` 成交率；`test_2026` Top-50 扣双边 `10 bps` 成本后年化净超额 `+17.39%`（`IR=+1.654`），`B2_hgb_exec_v52` 在 `gate / test_2025 / test_2026` 三时期 Top-50 扣费净超额全为正。

2. **Track B（16 档收益分布 PMF 与因果滚动校准轨道）**：
   将全量收敛的 `M1_compact_mlp_full`（`6,734,838` 行）与因果序列网络 `M6_evolved_v52_r2` 的 16 档 softmax 概率以 **50 / 50** 平均合成 `hybrid_pmf`，再计算两类严格外推概率：
   - **静态 Platt 概率**（`cal_2024` 拟合，开启 `allow_negative=False` 正斜率守护）。
   - **60 日因果滚动先验平移校准**：固定来自 `cal_2024` 的正斜率，在预测日 `t` 仅使用截至 `t` 日收盘已结算的 `d' in [t - 60 - h, t - h]` 真实胜率（与 `0.5` 做 `0.25` 收缩平滑），依据 Saerens 先验平移公式修正 log-odds 截距，Gate 0 证实逐位零未来泄漏。该校准将 `gate / 2025` 的 h=5 logloss 分别从 `0.8132 / 0.8103` 降至 `0.7081 / 0.6998`。

---

## 2. 三个核心组件

### ① `M6_evolved_v52_r2`（`v5_core.py: EvolvedCausalNetV2`，46,161 参数）
- **序列支路（`19` 维纯个股时变序列，`L=20`）**：`actual` 观测掩码 + `ret_1`, `overnight`, `intraday`, `range`, `close_loc`, `upper_shadow`, `lower_shadow`, `vol_ratio20`, `amt_ratio20`, `log1p_turnover`, `ma5_ratio`, `volatility_20`, `ma20_ratio`, `pos20`, `pos60`, `atr14_norm`, `rally_from_low20`, `dd_from_high20`。经过 `1×1` 投影到 `d=40` 与 3 个左填充因果残差膨胀卷积块（`dilation = 1, 2, 4`，`LayerNorm(d)` 通道归一化），输出末步隐藏态与掩码加权均值、标准差及“近 5 日减前 15 日”多尺度因果差分向量（`4d = 160` 维）。
- **截面快照与前序周期上下文（`29` 维纯个股快照 + `24` 维前序周/月上下文）**：14 个当日横截面 z-score 特征 + 15 个状态/板块/ST/预热可用性掩码；前序已完结周/月特征经过独立门控残差网络 `sigmoid(ctx_gate)`（严格断言 `source_end < origin`）。
- **三头输出**：`head_pmf`（`H=[1,2,5,20] × 16` 档分布，交叉熵 + `0.1×RPS` 损失）、`head_cc_rank`（Close-to-Close 截面排名，Smooth L1）、`head_oo_rank`（可执行 Next-Open 截面排名，Smooth L1）。

### ② `B2_hgb_exec_v52`（`panel_store.py: build_r2_snap` + `HistGradientBoostingRegressor`）
- 输入 `91` 维纯个股与前序上下文扁平特征（近一日末值、20 日均值、近 5 日与 20 日均差、29 维纯个股快照、8 维关键周/月动量波动特征），针对 `H=[1,2,5,20]` 分别拟合 `max_iter=100, max_leaf_nodes=31, min_samples_leaf=300, l2_regularization=10.0` 梯度提升回归树，训练集抽样 `440,876` 行（`stride=16`）。

### ③ `M1_compact_mlp_full`（`v5_core.py: CompactMLP`，6,816 参数）
- 沿用经全量 `6,734,838` 行（`3` epochs，`best_epoch=1`）收敛后的 40 维窗口汇总特征与两层残差式 SiLU MLP，专门向 Track B 提供稳定的 16 档校准分布底座。

---

## 3. 时间切分、防泄漏审计与边界

- **严格 Purge 切分**（`build_matrices`）：
  `train <= 2023-12-04 (idx<=1692)` → 20 日 purge → `es (2024-01-02..04-16)` → 20 日 purge → `cal (2024-05-17..08-21)` → 20 日 purge → `gate (2024-09-20..12-04)` → 20 日 purge → `test_2025..2026 (2025-01-02..2026-12-16)`。
- **Gate 0 构造性零泄漏测试**：每次运行 `v52_final.py --mode assemble / train` 及 `test_v52_final.py` 时自动截断扰动 `d > origin` 的未来所有行情与环境均值，验证 `v51`、`v52` 特征、截面标准化与 60 日滚动先验全部**逐位相等**，并通过 `EvidenceGraph` 组消融确认有效信号来源。
- **边界约束**：目前保存的 `M6_evolved_v52_r2` 权重基于 `stride=6`（`1,133,570` 行）训练，`M1_compact_mlp_full` 基于全量 `6,734,838` 行；未来如开启 GPU 全量训练，请运行 `v52_final.py --mode train --device auto --full-train`。
