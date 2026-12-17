# v5.2_complete — A 股多周期因果预测最终版（v5.2 Final）

生成/定型日期：2026-12-17  
状态：**已完成数据集与 `_cache` 全量一致化修复（含 `2026-07-06` 主板 ST 10% 规则），完成双轨混合架构整合与 CLI 交付；仅保留最终 `v5.2 Final` 版本与完整数据资产，其余旧版已清理。**

---

## 目录结构

```
v5.2_complete/
├── README.md                                # 本文件
├── ARCHITECTURE.md                          # v5.2 Final 双轨系统架构说明
├── requirements.txt                         # Python 依赖
├── experiments/
│   ├── data_v5/                             # v5.2 Final 全部核心源码与验证测试
│   │   ├── v5_core.py                       # 切分边界、PMF/RPS 损失、因果滚动校准、CompactMLP、EvolvedCausalNetV2
│   │   ├── panel_store.py                   # FastPanelStore、DualPrep、T+1 实盘模拟器、截面排序与指标
│   │   ├── period_context.py                # 严格已完结周/月周期上下文模块与审计
│   │   ├── evidence_graph.py                # 证据溯源与反事实组消融判定
│   │   ├── v52_final.py                     # 统一 CLI：--mode assemble / infer / train
│   │   └── test_v52_final.py                # 全套回归、数据同步、ST规则、Gate 0 与推理集成测试
│   └── full_training_v52/                   # v5.2 Final 模型权重、预处理器、校准与回执
│       ├── M6_evolved_v52_r2_checkpoint.pt  # 纯个股三头因果序列网络（1,133,570 样本；46,161 参数）
│       ├── M1_compact_mlp_full_checkpoint.pt# 全量收敛分布 MLP（6,734,838 样本；6,816 参数）
│       ├── B2_hgb_exec_v52_bundle.pkl       # 纯个股可执行 Next-Open 排序 HGB 回归树（440,876 样本）
│       ├── prep_v52_final.npz               # 仅由 <=2023-12-01 训练集拟合的标准化统计量
│       ├── calibration_v52_final.json       # 正斜率守护 Platt 校准参数与 cal 先验基准
│       ├── gate0_receipt.json               # 未来扰动零泄漏回执（v51 / v52 / rolling_prior 逐位一致）
│       ├── limit_projection_diagnostic.json # 16 档涨跌停边界截断检验（10 万行）
│       └── v52_final_report.json            # 最终双轨评测、20 日区块 Bootstrap 与 T+1 经济学全量报告
├── research/
│   └── v5.2/                                # 精简后的最终演进报告与数据字典/完整性清单
│       ├── v52-evolution-report.md          # v5.1 诊断 -> v5.2 两轮架构进化与最终基准报告
│       ├── annotation-catalog.{md,json}     # 201 列字段说明与样例
│       ├── data-completeness-audit.{md,json}# 数据完整性审计
│       ├── data-manifest.json               # 数据清单元数据
│       └── sample-annotated-record.json     # 完整标注单条样例
└── data/
    └── processed/
        └── full_a_share_complete_v1/        # 完整数据集（10,517,986 行 × 201 列）
            ├── year=2016..2026/data.parquet # 年度分区（含 2026-07-06 主板 ST 10% 规则持久化修复）
            ├── _cache/                      # 与 v4 Parquet 零误差重同步的 mmap/npy 缓存
            ├── timeframes/                  # 已完结周/月上下文 parquet
            ├── manifest.json / validation_receipt.json / symbols.csv / README.md
```

---

## 数据集（`full_a_share_complete_v1`）

- `10,517,986` 行 × `201` 列、`2,428` 个交易日（`2016-12-16` 至 `2026-12-16`）、`5,474` 只活跃证券（`sid=3025` `301639.SZ` 无行情）。
- `(sid, date)` `0` 重复；OHLC 非法值 `0`。
- 已完成底层修复：`18` 个涨跌停相关 `_cache/*.npy` 全部按 `v4` 重建对齐；`year=2026/data.parquet` 及 `_cache/` 已同步修复 `2026-07-06` 后主板 ST（5%→10%）涨跌停旗标与 20 日计数/连板/前瞻衍生列（`{2016, 2023, 2026}` 校验 `0` 误差）。
- 已知保留边界：`is_st` 沪市主板历史缺失 `23.66%`；无北交所；无时点 PIT 行业（不进主模型）；无真实盘口委托与持仓身份；`2025–2026` 属于已探索时间外诊断。

---

## 快速验证与日常命令

```bash
# 1. 全量契约、数据同步、ST 规则、Gate 0 与推理集成测试
.venv/bin/python experiments/data_v5/test_v52_final.py

# 2. 任意交易日选股与胜率推理（秒级快速加载最近两年 Parquet）
.venv/bin/python experiments/data_v5/v52_final.py --mode infer --fast-recent --date 2026-12-16 --top-n 50 --out predictions_20261216.csv

# 3. 重建双轨集成评估与全量回执（无需重新跑耗时数小时的神经网络全量训练）
.venv/bin/python experiments/data_v5/v52_final.py --mode assemble

# 4. 未来需要 GPU/MPS 执行完整全量重训时（--full-train 使用全部 6,734,838 行训练 M6）
.venv/bin/python experiments/data_v5/v52_final.py --mode train --device auto --full-train --epochs 4
```

> 注：本 GitHub 仓库出于大文件限制，通过 `.gitignore` 自动排除了 `6.0GB` 原始行情数据集（`data/processed/full_a_share_complete_v1/`）、`.venv/` 与 `.pt/.pkl/.npz` 二进制权重文件；完整本地评估回执 JSON 与全部源码/文档已纳入版本库。

详见 [ARCHITECTURE.md](ARCHITECTURE.md) 与 [v52-evolution-report.md](research/v5.2/v52-evolution-report.md)。
